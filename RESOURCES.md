# Resources used

## Task
- Assessment PDF supplied by the company (AI Research Intern: Models, Data & Evals)
- Dataset: ai4bharat/naamapadam, https://huggingface.co/datasets/ai4bharat/naamapadam
- Paper (as cited on the dataset card): Mhaske et al., "Naamapadam: A Large-Scale Named Entity
  Annotated Data for Indic Languages", arXiv:2212.10168 (2022)
- Dataset card: https://huggingface.co/datasets/ai4bharat/naamapadam
- Loading script (read for URL pattern, configs, label order, licence string):
  https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py

## AI assistance
- Claude (Anthropic) was used as a coding assistant throughout and for documentation as well.
  I ran, reviewed and can explain all code in this repo.

## Libraries, tutorials, notebooks, papers
- Model cards read for candidate selection: Qwen/Qwen2.5-1.5B-Instruct, Qwen/Qwen3-1.7B, Qwen/Qwen3.5-0.8B,
  google/gemma-3-1b-it, meta-llama/Llama-3.2-1B-Instruct (all on huggingface.co)
- Unsloth, "Gemma 3: How to Run & Fine-tune" (float16 overflow of Gemma 3 on T4-class GPUs):
  https://docs.unsloth.ai/basics/gemma-3-how-to-run-and-fine-tune
- Qwen3.5 requirements (transformers >= 5.2.0): NVIDIA Megatron Bridge Qwen 3.5 docs