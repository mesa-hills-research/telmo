# Granite Speech 5.0 470M TurboCTC goldens

The reference outputs for IBM's Granite Speech 5.0 470M TurboCTC come from `GraniteSpeech5ForCTC` in transformers. The model ran on the CPU in float32 on five LibriSpeech clips and one Japanese FLEURS clip. The LibriSpeech WAV files are in `../parakeet-tdt-0.6b-v3/`.

Each clip has a safetensors file. The full set of outputs includes:

- Features and outputs of encoder blocks 0, 1, 7, and 15
- The self-conditioning injection after block 7
- The CTC argmax and corresponding logit for each frame
- All logits for two frames
- Tokens

The 40 s clip and the FLEURS clip have fewer tensors. `manifest.json` lists the tensors, clips, model revision, package versions, and commands. The scripts that generated the files are in `../scripts/`.

`tokenizer-vectors.json` contains the decoded text for every token ID and for 400 random sequences of IDs.

## Licences

- Audio from the LibriSpeech ASR corpus, (c) 2014 Vassil Panayotov, https://www.openslr.org/12, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- Audio from FLEURS (google/fleurs, https://huggingface.co/datasets/google/fleurs, revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd), CC BY 4.0. The clip is the dataset's float WAV converted to 16-bit PCM.
- Tensors and tokenizer vectors derived from the model ibm-granite/granite-speech-5.0-470m-turboctc by IBM, https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc (revision 1dd23f46f6d4e6eae2531982ba2e33220086dd97), Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). They are the model's outputs on these clips and its tokenizer's decoded text.
