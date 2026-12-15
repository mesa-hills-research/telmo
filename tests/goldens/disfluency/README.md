# Disfluency tagger goldens

`tests/disfluency_goldens.rs` checks that Telmo's tokenizer produces the same token IDs as the Ettin encoder 68M tokenizer. `tokenizer-vectors.json` contains 202 made-up strings and their expected IDs. The reference IDs come from Hugging Face tokenizers 0.23.3 with jhu-clsp/ettin-encoder-68m at revision ac19ae4bc51093b31c475665ac872a936d056cc2.

## Licence

The ids come from Ettin's tokenizer, under the MIT License, Copyright (c) 2025 Johns Hopkins University Center for Language and Speech Processing. NOTICE at the repository's root has the licence's full text.
