from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from transformers import (
    AutoFeatureExtractor,
    MimiModel,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeProcessor,
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_omni_utils import process_mm_info

ASSETS_DIR = Path("/home/robin/Qwen3-Omni/assets")
INPUT_AUDIO = ASSETS_DIR / "input.wav"
TARGET_AUDIO = ASSETS_DIR / "output.wav"
MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MIMI_REPO_ID = "kyutai/mimi"
SPEAKER = "Ethan"
USE_AUDIO_IN_VIDEO = True
TALKER_USE_AUDIO_IN_VIDEO = False
NUM_CODE_GROUPS = 16  # Total number of RVQ layers (layer 0 for Talker, 1-15 for CodePredictor)


def encode_audio_to_codes(audio_path: Path, feature_extractor, mimi_model, device: torch.device) -> torch.Tensor:
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio_inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt")
    audio_tensor = torch.as_tensor(audio_inputs["input_values"], dtype=mimi_model.dtype)
    if audio_tensor.ndim == 2:
        audio_tensor = audio_tensor.unsqueeze(1)
    elif audio_tensor.ndim != 3:
        raise ValueError(f"Unexpected Mimi input shape: {audio_tensor.shape}")
    audio_tensor = audio_tensor.to(device)
    with torch.no_grad():
        codes = mimi_model.encode(audio_tensor).audio_codes
    return codes.to(device)


def tokens_to_codes(
    tokens: torch.Tensor,
    codebook_size: int,
    num_quantizers: int,
    num_frames: int,
) -> torch.Tensor:
    layer0 = tokens.unsqueeze(1)
    others = torch.zeros(tokens.shape[0], num_quantizers - 1, tokens.shape[1], device=tokens.device, dtype=tokens.dtype)
    codes = torch.cat([layer0, others], dim=1)
    return codes


def align_codebook_dim(codes: torch.Tensor, target_quantizers: int) -> torch.Tensor:
    current = codes.shape[1]
    if current == target_quantizers:
        return codes
    if current < target_quantizers:
        raise ValueError(f"Mimi codes have {current} quantizers but model expects {target_quantizers}.")
    return codes[:, :target_quantizers, :]


def build_talker_prefix(
    model: Qwen3OmniMoeForConditionalGeneration,
    thinker_outputs,
    input_ids: torch.Tensor,
    speaker_name: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    config = model.config
    thinker_embed = thinker_outputs.hidden_states[0].to(device)
    accept_layer = config.talker_config.accept_hidden_layer
    thinker_hidden = thinker_outputs.hidden_states[accept_layer].to(device)

    im_start_positions = torch.nonzero(input_ids[0] == config.im_start_token_id).view(-1)
    im_start_indexes = torch.cat(
        (
            im_start_positions,
            torch.tensor([input_ids.shape[1]], device=input_ids.device, dtype=input_ids.dtype),
        ),
        dim=0,
    )

    multimodal_mask = (
        (input_ids == config.thinker_config.audio_token_id)
        | (input_ids == config.thinker_config.image_token_id)
        | (input_ids == config.thinker_config.video_token_id)
    ).to(device)

    talker_special_tokens = torch.tensor(
        [[config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id]],
        device=thinker_embed.device,
        dtype=input_ids.dtype,
    )
    # Handle LoRA-wrapped thinker model
    thinker_embeddings = model.thinker.get_input_embeddings()
    if hasattr(thinker_embeddings, 'base_layer'):
        thinker_embeddings = thinker_embeddings.base_layer
    tts_bos_embed, tts_eos_embed, tts_pad_embed = (
        model.talker.text_projection(thinker_embeddings(talker_special_tokens))
        .to(device)
        .chunk(3, dim=1)
    )

    speaker_id = config.talker_config.speaker_id.get(speaker_name.lower())
    if speaker_id is None:
        raise ValueError(f"Speaker {speaker_name} not supported by the current checkpoint.")

    talker_input_embeds, talker_input_ids = [], []
    trailing_text_hidden = None

    for i in range(len(im_start_indexes) - 1):
        im_start_index = im_start_indexes[i]
        segment_end_index = im_start_indexes[i + 1]
        role_token = input_ids[0][im_start_index + 1]
        if role_token == config.user_token_id:
            user_part = model._get_talker_user_parts(
                im_start_index,
                segment_end_index,
                multimodal_mask,
                thinker_hidden,
                thinker_embed,
            )
            talker_input_embeds.append(user_part)
            talker_input_ids.append(input_ids[:, im_start_index:segment_end_index])
        elif role_token == config.assistant_token_id and i == len(im_start_indexes) - 2:
            assistant_embeds, assistant_ids, trailing_text_hidden = model._get_talker_assistant_parts(
                im_start_index,
                segment_end_index,
                speaker_id,
                thinker_embed,
                tts_pad_embed,
                tts_bos_embed,
                tts_eos_embed,
            )
            talker_input_embeds.append(assistant_embeds)
            talker_input_ids.append(assistant_ids)

    if trailing_text_hidden is None:
        raise RuntimeError("Failed to build trailing_text_hidden for talker training.")

    talker_input_embed = torch.cat([embed.to(device) for embed in talker_input_embeds], dim=1)
    talker_input_id = torch.cat([ids.to(device) for ids in talker_input_ids], dim=1)
    return talker_input_embed, talker_input_id, trailing_text_hidden.to(device), tts_pad_embed


def main():
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype="auto",
        device_map="auto",
        attn_implementation="sdpa",
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)
    feature_extractor = AutoFeatureExtractor.from_pretrained(MIMI_REPO_ID)

    talker_device = next(model.talker.parameters()).device
    # If model is offloaded or initialized on meta device, use explicit CUDA/CPU
    if talker_device.type == "meta":
        execution_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Warning: Model parameters are on meta device. Using {execution_device} for execution.")
    else:
        execution_device = talker_device
    
    print(f"Using execution device: {execution_device}")

    mimi_model = MimiModel.from_pretrained(MIMI_REPO_ID, torch_dtype=model.talker.dtype).to(execution_device)
    mimi_model.eval()
    for param in mimi_model.parameters():
        param.requires_grad_(False)

    # Freeze Code2Wav
    for param in model.code2wav.parameters():
        param.requires_grad_(False)
    
    # Apply LoRA to Thinker for memory-efficient training
    print("Applying LoRA to Thinker...")
    lora_config = LoraConfig(
        r=8,  # Reduced rank for memory
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],  # Only attention projections
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model.thinker = get_peft_model(model.thinker, lora_config)
    model.thinker.print_trainable_parameters()
    
    # Enable training
    model.thinker.train()
    model.talker.train()
    
    # Enable gradient checkpointing only for Talker (Thinker with LoRA doesn't need it)
    # Note: gradient_checkpointing with LoRA can cause issues
    model.talker.model.gradient_checkpointing_enable()
    
    # Clear cache before training
    torch.cuda.empty_cache()

    # Target text for Thinker training
    TARGET_TEXT = "채널톡은 기업과 고객의 커뮤니케이션을 위한 올인원 AI 메신저 및 비즈니스 솔루션입니다."

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(INPUT_AUDIO)},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": TARGET_TEXT,
                },
            ],
        },
    ]

    text = processor.apply_chat_template(conversation, add_generation_prompt=False, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
    batch = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=USE_AUDIO_IN_VIDEO,
    )

    thinker_device = next(model.thinker.parameters()).device
    batch = batch.to(thinker_device if thinker_device.type != "meta" else execution_device)
    
    for key, value in batch.items():
        if torch.is_tensor(value) and value.is_floating_point():
            batch[key] = value.to(model.thinker.dtype)

    audio_feature_lengths = None
    if "feature_attention_mask" in batch:
        audio_feature_lengths = batch["feature_attention_mask"].sum(dim=1)

    # ========================================
    # Prepare Thinker labels
    # ========================================
    # Find the position where assistant response starts
    input_ids = batch["input_ids"]
    
    # Create labels: -100 for input tokens (user + prompt), actual token ids for assistant response
    # We need to find where the assistant's response starts
    # The format is: ... <|im_start|>assistant\n{response}<|im_end|>
    
    # Tokenize just the target text to find its tokens
    target_tokens = processor.tokenizer(TARGET_TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"]
    target_len = target_tokens.shape[1]
    
    # Create labels: mask everything except the assistant's response
    thinker_labels = input_ids.clone()
    
    # Find assistant token position
    assistant_token_id = model.config.assistant_token_id
    im_start_token_id = model.config.im_start_token_id
    
    # Find the last <|im_start|>assistant sequence
    assistant_start_idx = None
    for idx in range(input_ids.shape[1] - 1):
        if input_ids[0, idx] == im_start_token_id:
            # Check if next token is assistant
            if idx + 1 < input_ids.shape[1] and input_ids[0, idx + 1] == assistant_token_id:
                assistant_start_idx = idx
    
    if assistant_start_idx is not None:
        # Mask everything before the assistant's actual text response
        # Format: <|im_start|>assistant\n{text}<|im_end|>
        # We want to predict from the text onwards, so mask <|im_start|>assistant\n
        response_start_idx = assistant_start_idx + 3  # Skip <|im_start|>, assistant, \n
        thinker_labels[:, :response_start_idx] = -100
    else:
        # Fallback: mask first half (rough approximation)
        thinker_labels[:, :input_ids.shape[1] // 2] = -100
    
    # Move labels to device
    thinker_labels = thinker_labels.to(execution_device)

    target_codes = encode_audio_to_codes(TARGET_AUDIO, feature_extractor, mimi_model, execution_device).long()
    target_codes = align_codebook_dim(target_codes, model.code2wav.config.num_quantizers)
    
    # Collect trainable parameters
    thinker_params = [p for p in model.thinker.parameters() if p.requires_grad]
    talker_params = [p for p in model.talker.parameters() if p.requires_grad]
    
    print(f"Thinker trainable params: {sum(p.numel() for p in thinker_params):,}")
    print(f"Talker trainable params: {sum(p.numel() for p in talker_params):,}")
    
    # Use SGD with momentum for memory efficiency
    optimizer = torch.optim.SGD(
        [
            {"params": thinker_params, "lr": 5e-4, "momentum": 0.9},  # Higher LR for LoRA
            {"params": talker_params, "lr": 1e-4, "momentum": 0.9},   # Higher LR for Talker
        ],
    )
    
    # Training settings
    GRADIENT_ACCUMULATION_STEPS = 1
    NUM_EPOCHS = 1000  # Increase epochs for better MTP training
    
    num_mtp_layers = NUM_CODE_GROUPS - 1  # 15 layers for CodePredictor
    codec_eos_id = model.config.talker_config.codec_eos_token_id

    for i in tqdm(range(NUM_EPOCHS), desc="Training"):
        # Only zero grad at accumulation boundaries
        if i % GRADIENT_ACCUMULATION_STEPS == 0:
            optimizer.zero_grad(set_to_none=True)

        # ========================================
        # Part 0: Thinker Training (Text Generation)
        # ========================================
        # Run thinker forward with labels for loss computation
        thinker_outputs = model.thinker(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            input_features=batch.get("input_features"),
            feature_attention_mask=batch.get("feature_attention_mask"),
            audio_feature_lengths=audio_feature_lengths,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            output_hidden_states=True,
            return_dict=True,
            labels=thinker_labels,
        )
        thinker_loss = thinker_outputs.loss if thinker_outputs.loss is not None else torch.tensor(0.0, device=execution_device)

        # ========================================
        # Part 1: Talker Training (Layer 0)
        # ========================================
        # Build talker prefix from thinker outputs
        talker_input_embed, talker_input_ids, trailing_text_hidden, tts_pad_embed = build_talker_prefix(
            model=model,
            thinker_outputs=thinker_outputs,
            input_ids=batch["input_ids"],
            speaker_name=SPEAKER,
            device=execution_device,
        )
        
        # Get target codes
        layer0_codes = target_codes[:, 0, :]  # [batch, num_tokens]
        num_codec_tokens = layer0_codes.shape[1]
        
        # Get embeddings
        layer0_embeds = model.talker.get_input_embeddings()(layer0_codes.to(execution_device))
        predictor_embeds = model.talker.code_predictor.get_input_embeddings()
        
        # ========================================
        # Talker Input Construction (Teacher Forcing)
        # ========================================
        # In generation (autoregressive):
        #   Input at step t = sum(all_layer_embeds[t-1]) + trailing_text_hidden[t-1]
        #   Output at step t = predict layer0_code[t]
        #
        # For training with teacher forcing:
        #   We shift the inputs: input[t] predicts output[t]
        #   So input[t] should be based on ground truth codes at position t-1
        #   But for the first codec token, input comes from the prefix (codec_bos)
        #
        # The prefix already contains the codec_bos token at the end.
        # For subsequent positions, we need: sum(all_layer_embeds[t-1]) + trailing_text_hidden[t-1]
        
        # Sum embeddings from all layers for each position
        all_layer_embeds_sum = layer0_embeds.clone()
        for j in range(len(predictor_embeds)):
            layer_j_codes = target_codes[:, j + 1, :]
            emb = predictor_embeds[j](layer_j_codes.to(execution_device))
            all_layer_embeds_sum = all_layer_embeds_sum + emb
        
        # Build shifted input for codec tokens (teacher forcing)
        # Position 0 (first codec): predicted from prefix (already included in talker_input_embed)
        # Position 1: input = all_layer_embeds[0] + trailing_text_hidden[0]
        # Position 2: input = all_layer_embeds[1] + trailing_text_hidden[1]
        # ...
        # Position N-1: input = all_layer_embeds[N-2] + trailing_text_hidden[N-2]
        # EOS: input = all_layer_embeds[N-1] + trailing_text_hidden[N-1]
        
        text_len = trailing_text_hidden.shape[1]
        
        # Build codec input embeddings (shifted by 1 for teacher forcing)
        codec_input_embeds_list = []
        for pos in range(num_codec_tokens):
            if pos == 0:
                # First codec token is predicted from prefix, but we still need an input
                # In the original model, the prefix ends with codec_bos embedding
                # The first codec prediction comes from the last position of prefix
                # So we don't need to add anything here for position 0
                # Actually, for teacher forcing, we need input at each position
                # Input at pos 0 is already the last element of prefix (codec_bos)
                # So for the codec sequence, we start from pos 0 predicting code[0]
                # Input for predicting code[0] = prefix[-1] (codec_bos)
                # Input for predicting code[1] = all_layer_embeds[0] + text[0]
                # ...
                # This means we need (num_codec_tokens - 1) + 1 (for EOS) shifted inputs
                continue
            
            # Input for predicting code[pos] = all_layer_embeds[pos-1] + text[pos-1]
            prev_pos = pos - 1
            if prev_pos < text_len:
                text_hidden = trailing_text_hidden[:, prev_pos:prev_pos+1, :]
            else:
                text_hidden = tts_pad_embed
            
            pos_embed = all_layer_embeds_sum[:, prev_pos:prev_pos+1, :] + text_hidden
            codec_input_embeds_list.append(pos_embed)
        
        # Input for predicting EOS = all_layer_embeds[num_codec_tokens-1] + text[num_codec_tokens-1]
        last_pos = num_codec_tokens - 1
        if last_pos < text_len:
            eos_text_hidden = trailing_text_hidden[:, last_pos:last_pos+1, :]
        else:
            eos_text_hidden = tts_pad_embed
        eos_input_embed = all_layer_embeds_sum[:, last_pos:last_pos+1, :] + eos_text_hidden
        codec_input_embeds_list.append(eos_input_embed)
        
        # Concatenate all codec inputs
        if codec_input_embeds_list:
            codec_input_embeds = torch.cat(codec_input_embeds_list, dim=1)
            codec_input_embeds = codec_input_embeds.to(model.talker.dtype)
            full_inputs_embeds = torch.cat([talker_input_embed, codec_input_embeds], dim=1)
        else:
            full_inputs_embeds = talker_input_embed
        
        # --- Labels for Talker (Layer 0) ---
        # Labels: predict code[0] at prefix[-1], code[1] at shifted_input[0], ..., EOS at shifted_input[-1]
        prefix_len = talker_input_embed.shape[1]
        labels_prefix = torch.full((1, prefix_len - 1), -100, dtype=torch.long, device=execution_device)
        labels_code = layer0_codes.to(execution_device)
        labels_eos = torch.tensor([[codec_eos_id]], device=execution_device)
        labels = torch.cat([labels_prefix, labels_code, labels_eos], dim=1)
        
        # --- Attention Mask ---
        seq_len = full_inputs_embeds.shape[1]
        attention_mask = torch.ones((1, seq_len), dtype=torch.long, device=execution_device)

        talker_outputs = model.talker(
            inputs_embeds=full_inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            trailing_text_hidden=trailing_text_hidden,
            tts_pad_embed=tts_pad_embed,
            talker_input_ids=None,
            use_audio_in_video=TALKER_USE_AUDIO_IN_VIDEO,
            audio_feature_lengths=None,
            image_grid_thw=None,
            video_grid_thw=None,
            video_second_per_grid=None,
            output_hidden_states=True,
        )
        talker_loss = talker_outputs.loss
        
        # ========================================
        # Part 2: CodePredictor Training (Layer 1-15)
        # ========================================
        # CodePredictor predicts layers 1-15 given:
        # - Input: [hidden, layer0_embed, layer1_embed, ..., layer_{k-1}_embed]
        # - Output: predict layer_k at the last position using lm_head[k-1]
        #
        # For efficient training, we batch all codec tokens together for each MTP layer
        
        # Get Talker's last hidden state
        talker_hidden = talker_outputs.hidden_states[0][-1] if isinstance(talker_outputs.hidden_states, tuple) else talker_outputs.hidden_states[-1]
        
        # Extract hidden states for codec token positions
        codec_hidden_start = prefix_len - 1
        codec_hidden_end = prefix_len - 1 + num_codec_tokens
        codec_hidden = talker_hidden[:, codec_hidden_start:codec_hidden_end, :]
        
        mtp_total_loss = 0.0
        code_predictor = model.talker.code_predictor
        batch_size = codec_hidden.shape[0]
        hidden_dim = codec_hidden.shape[2]
        
        # Get layer 0 embeddings
        layer0_embed_for_mtp = model.talker.get_input_embeddings()(layer0_codes.to(execution_device))
        
        # Reshape for batch processing: [batch * num_tokens, ...]
        hidden_flat = codec_hidden.reshape(-1, 1, hidden_dim)  # [batch * num_tokens, 1, hidden]
        layer0_flat = layer0_embed_for_mtp.reshape(-1, 1, hidden_dim)  # [batch * num_tokens, 1, hidden]
        
        # Train each MTP layer
        for mtp_layer_idx in range(num_mtp_layers):
            # Build input: [hidden, layer0, layer1, ..., layer_{mtp_layer_idx}]
            embed_list = [hidden_flat, layer0_flat]
            
            # Add previous layer embeddings (teacher forcing)
            for prev_layer in range(mtp_layer_idx):
                prev_codes = target_codes[:, prev_layer + 1, :].to(execution_device)  # [batch, num_tokens]
                prev_embed = predictor_embeds[prev_layer](prev_codes)  # [batch, num_tokens, hidden]
                prev_embed_flat = prev_embed.reshape(-1, 1, hidden_dim)
                embed_list.append(prev_embed_flat)
            
            mtp_inputs = torch.cat(embed_list, dim=1).to(model.talker.dtype)  # [batch * num_tokens, seq_len, hidden]
            
            # Target: layer_{mtp_layer_idx + 1}
            target_layer_codes = target_codes[:, mtp_layer_idx + 1, :].to(execution_device)  # [batch, num_tokens]
            target_labels = target_layer_codes.reshape(-1)  # [batch * num_tokens]
            
            # Forward through CodePredictor
            mtp_outputs = code_predictor(
                input_ids=None,
                inputs_embeds=mtp_inputs,
                generation_steps=mtp_layer_idx,
                use_cache=False,
            )
            
            # Get logits for the last position
            mtp_logits = mtp_outputs.logits[:, -1, :]  # [batch * num_tokens, vocab_size]
            
            # Compute loss
            mtp_layer_loss = F.cross_entropy(mtp_logits, target_labels)
            mtp_total_loss += mtp_layer_loss
        
        # Average MTP loss across layers
        mtp_avg_loss = mtp_total_loss / num_mtp_layers
        
        # Combined loss: Thinker + Talker + MTP
        # Weight MTP loss higher since it's harder to learn
        # Scale by gradient accumulation steps
        mtp_weight = 2.0  # Increase MTP loss weight
        total_loss = (thinker_loss + talker_loss + mtp_weight * mtp_avg_loss) / GRADIENT_ACCUMULATION_STEPS
        
        print(f"[train] step {i+1}/{NUM_EPOCHS} | thinker: {thinker_loss.item():.4f} | talker: {talker_loss.item():.4f} | mtp: {mtp_avg_loss.item():.4f} | total: {(total_loss * GRADIENT_ACCUMULATION_STEPS).item():.4f}")
        
        total_loss.backward()
        
        # Step optimizer at accumulation boundaries
        if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            optimizer.step()
        
    print("\n[Generation Test]")
    model.eval()

    # Test 1: Free generation (Thinker generates text freely)
    print("\n--- Test 1: Free Generation ---")
    conversation_gen = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(INPUT_AUDIO)},
            ],
        }
    ]

    text_gen = processor.apply_chat_template(conversation_gen, add_generation_prompt=True, tokenize=False)
    audios_gen, images_gen, videos_gen = process_mm_info(conversation_gen, use_audio_in_video=USE_AUDIO_IN_VIDEO)
    
    inputs_gen = processor(
        text=text_gen,
        audio=audios_gen,
        images=images_gen,
        videos=videos_gen,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=USE_AUDIO_IN_VIDEO,
    )
    inputs_gen = inputs_gen.to(execution_device).to(model.dtype)

    with torch.no_grad():
        text_ids, audio = model.generate(
            **inputs_gen,
            speaker=SPEAKER,
            thinker_return_dict_in_generate=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
        )

    if audio is not None:
        sf.write(
            ASSETS_DIR / "output_generated.wav",
            audio.reshape(-1).detach().cpu().float().numpy(),
            samplerate=24000,
        )
        print(f"[gen] saved audio to output_generated.wav")
        
        generated_text = processor.batch_decode(
            text_ids.sequences[:, inputs_gen["input_ids"].shape[1]:], 
            skip_special_tokens=True
        )[0]
        print(f"[gen] text: {generated_text[:200]}...")  # Truncate for display
    
    # Compare audio lengths
    print("\n--- Audio Length Comparison ---")
    import os
    for fname in ["output.wav", "output_generated.wav"]:
        fpath = ASSETS_DIR / fname
        if os.path.exists(fpath):
            audio_data, sr = sf.read(fpath)
            print(f"{fname}: {len(audio_data)/sr:.2f} seconds @ {sr} Hz")


if __name__ == "__main__":
    main()
