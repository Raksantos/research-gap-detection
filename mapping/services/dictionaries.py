from __future__ import annotations

from mapping.models import Entity

EntityDict = dict[str, list[str]]
FrameworkDict = dict[str, list[dict[str, str]]]


METHODS: EntityDict = {
    "Transformer": ["transformer", "transformers"],
    "BERT": ["bert"],
    "RoBERTa": ["roberta"],
    "ALBERT": ["albert"],
    "ELECTRA": ["electra"],
    "XLNet": ["xlnet"],
    "GPT": ["gpt"],
    "GPT-2": ["gpt-2", "gpt2"],
    "GPT-3": ["gpt-3", "gpt3"],
    "GPT-4": ["gpt-4", "gpt4"],
    "T5": ["t5"],
    "BART": ["bart"],
    "Llama": ["llama", "llama 2", "llama 3"],
    "Mistral": ["mistral"],
    "Claude": ["claude"],
    "Gemini": ["gemini"],
    "LSTM": ["lstm", "long short-term memory"],
    "GRU": ["gru"],
    "RNN": ["rnn", "recurrent neural network"],
    "CNN": ["cnn", "convolutional neural network"],
    "ResNet": ["resnet"],
    "U-Net": ["u-net", "unet"],
    "VGG": ["vgg"],
    "Attention": ["attention mechanism", "self-attention", "multi-head attention"],
    "Graph Neural Network": ["graph neural network", "gnn"],
    "GCN": ["gcn", "graph convolutional network"],
    "GAT": ["gat", "graph attention network"],
    "SVM": ["svm", "support vector machine"],
    "Random Forest": ["random forest"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "k-NN": ["k-nn", "knn", "k-nearest neighbors"],
    "Naive Bayes": ["naive bayes"],
    "Decision Tree": ["decision tree"],
    "Reinforcement Learning": ["reinforcement learning"],
    "Q-learning": ["q-learning"],
    "PPO": ["ppo", "proximal policy optimization"],
    "DQN": ["dqn", "deep q-network"],
    "GAN": ["gan", "generative adversarial network"],
    "VAE": ["vae", "variational autoencoder"],
    "Diffusion Model": ["diffusion model", "diffusion models"],
    "DDPM": ["ddpm"],
    "Stable Diffusion": ["stable diffusion"],
    "Fine-tuning": ["fine-tuning", "fine tuning"],
    "LoRA": ["lora", "low-rank adaptation"],
    "RLHF": ["rlhf", "reinforcement learning from human feedback"],
    "DPO": ["dpo", "direct preference optimization"],
    "RAG": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "Chain-of-Thought": ["chain-of-thought", "chain of thought", "cot"],
    "ReAct": ["react prompting"],
    "Knowledge Distillation": ["knowledge distillation"],
    "Contrastive Learning": ["contrastive learning"],
    "Self-supervised Learning": ["self-supervised learning"],
}

DATASETS: EntityDict = {
    "ImageNet": ["imagenet"],
    "CIFAR-10": ["cifar-10", "cifar10"],
    "CIFAR-100": ["cifar-100", "cifar100"],
    "MNIST": ["mnist"],
    "Fashion-MNIST": ["fashion-mnist", "fashion mnist"],
    "COCO": ["coco dataset", "ms coco", "ms-coco"],
    "Pascal VOC": ["pascal voc"],
    "Open Images": ["open images"],
    "SQuAD": ["squad"],
    "SQuAD 2.0": ["squad 2.0", "squad v2"],
    "GLUE": ["glue benchmark", "glue"],
    "SuperGLUE": ["superglue"],
    "MMLU": ["mmlu"],
    "HellaSwag": ["hellaswag"],
    "ARC": ["arc benchmark", "ai2 reasoning challenge"],
    "TruthfulQA": ["truthfulqa"],
    "GSM8K": ["gsm8k"],
    "BIG-bench": ["big-bench", "big bench"],
    "MS MARCO": ["ms marco", "ms-marco"],
    "Natural Questions": ["natural questions"],
    "TriviaQA": ["triviaqa"],
    "HotpotQA": ["hotpotqa"],
    "Wikipedia": ["wikipedia corpus"],
    "Common Crawl": ["common crawl"],
    "C4": ["c4 dataset"],
    "The Pile": ["the pile"],
    "WMT": ["wmt"],
    "IMDB": ["imdb"],
    "SST-2": ["sst-2", "sst2", "stanford sentiment treebank"],
    "Yelp": ["yelp reviews"],
    "Amazon Reviews": ["amazon reviews"],
    "LibriSpeech": ["librispeech"],
    "CoNLL-2003": ["conll-2003", "conll 2003"],
    "OntoNotes": ["ontonotes"],
}

TASKS: EntityDict = {
    "Text Classification": ["text classification"],
    "Image Classification": ["image classification"],
    "Question Answering": ["question answering", "qa"],
    "Reading Comprehension": ["reading comprehension"],
    "Machine Translation": ["machine translation"],
    "Summarization": ["summarization"],
    "Abstractive Summarization": ["abstractive summarization"],
    "Extractive Summarization": ["extractive summarization"],
    "Named Entity Recognition": ["named entity recognition", "ner"],
    "Sentiment Analysis": ["sentiment analysis"],
    "Object Detection": ["object detection"],
    "Semantic Segmentation": ["semantic segmentation"],
    "Instance Segmentation": ["instance segmentation"],
    "Speech Recognition": ["speech recognition", "asr"],
    "Speech Synthesis": ["speech synthesis", "text-to-speech", "tts"],
    "Language Modeling": ["language modeling"],
    "Information Retrieval": ["information retrieval"],
    "Clustering": ["clustering"],
    "Regression": ["regression"],
    "Dependency Parsing": ["dependency parsing"],
    "Coreference Resolution": ["coreference resolution"],
    "Relation Extraction": ["relation extraction"],
    "Dialogue Generation": ["dialogue generation"],
    "Code Generation": ["code generation"],
    "Image Generation": ["image generation"],
    "Text-to-Image": ["text-to-image"],
    "Few-shot Learning": ["few-shot learning", "few shot learning"],
    "Zero-shot Learning": ["zero-shot learning", "zero shot learning"],
}

METRICS: EntityDict = {
    "Accuracy": ["accuracy"],
    "Precision": ["precision"],
    "Recall": ["recall"],
    "F1": ["f1-score", "f1 score", "f1"],
    "BLEU": ["bleu"],
    "ROUGE": ["rouge", "rouge-1", "rouge-2", "rouge-l"],
    "METEOR": ["meteor"],
    "BERTScore": ["bertscore"],
    "AUC": ["auc"],
    "AUC-ROC": ["auc-roc", "roc-auc"],
    "MAE": ["mae", "mean absolute error"],
    "MSE": ["mse", "mean squared error"],
    "RMSE": ["rmse", "root mean squared error"],
    "MAPE": ["mape"],
    "Perplexity": ["perplexity"],
    "NDCG": ["ndcg"],
    "MRR": ["mrr", "mean reciprocal rank"],
    "MAP": ["mean average precision"],
    "IoU": ["iou", "intersection over union"],
    "WER": ["wer", "word error rate"],
    "CER": ["cer", "character error rate"],
    "Exact Match": ["exact match"],
    "Top-k Accuracy": ["top-k accuracy", "top-1 accuracy", "top-5 accuracy"],
}

DEFAULT_DICTIONARIES: dict[str, EntityDict] = {
    Entity.Type.METHOD: METHODS,
    Entity.Type.DATASET: DATASETS,
    Entity.Type.TASK: TASKS,
    Entity.Type.METRIC: METRICS,
}

FRAMEWORKS_BY_METHOD: FrameworkDict = {
    "Transformer": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"},
        {"name": "PyTorch", "url": "https://github.com/pytorch/pytorch"},
    ],
    "BERT": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"}
    ],
    "RoBERTa": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"}
    ],
    "GPT": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"}
    ],
    "T5": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"}
    ],
    "BART": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"}
    ],
    "Llama": [
        {"name": "llama.cpp", "url": "https://github.com/ggerganov/llama.cpp"},
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"},
    ],
    "Mistral": [
        {"name": "Transformers", "url": "https://github.com/huggingface/transformers"}
    ],
    "CNN": [
        {"name": "torchvision", "url": "https://github.com/pytorch/vision"}
    ],
    "ResNet": [
        {"name": "torchvision", "url": "https://github.com/pytorch/vision"}
    ],
    "U-Net": [
        {"name": "MONAI", "url": "https://github.com/Project-MONAI/MONAI"}
    ],
    "Graph Neural Network": [
        {"name": "PyG", "url": "https://github.com/pyg-team/pytorch_geometric"},
        {"name": "DGL", "url": "https://github.com/dmlc/dgl"},
    ],
    "GCN": [
        {"name": "PyG", "url": "https://github.com/pyg-team/pytorch_geometric"}
    ],
    "GAT": [
        {"name": "PyG", "url": "https://github.com/pyg-team/pytorch_geometric"}
    ],
    "XGBoost": [
        {"name": "XGBoost", "url": "https://github.com/dmlc/xgboost"}
    ],
    "LightGBM": [
        {"name": "LightGBM", "url": "https://github.com/microsoft/LightGBM"}
    ],
    "PPO": [
        {"name": "Stable-Baselines3", "url": "https://github.com/DLR-RM/stable-baselines3"}
    ],
    "DQN": [
        {"name": "Stable-Baselines3", "url": "https://github.com/DLR-RM/stable-baselines3"}
    ],
    "Diffusion Model": [
        {"name": "Diffusers", "url": "https://github.com/huggingface/diffusers"}
    ],
    "Stable Diffusion": [
        {"name": "Diffusers", "url": "https://github.com/huggingface/diffusers"}
    ],
    "LoRA": [
        {"name": "PEFT", "url": "https://github.com/huggingface/peft"}
    ],
    "RAG": [
        {"name": "LlamaIndex", "url": "https://github.com/run-llama/llama_index"},
        {"name": "LangChain", "url": "https://github.com/langchain-ai/langchain"},
    ],
}
