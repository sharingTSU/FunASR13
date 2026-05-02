import os
import re
import math
import json
import argparse
from collections import Counter
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.metrics.pairwise import cosine_similarity


class HotwordDistiller:
    def __init__(
        self,
        model_name: str = 'distilbert-base-uncased',
        alpha: float = 0.5,
        beta: float = 0.5,
        weight_range: str = '1-100',
        top_k: int = 10,
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.alpha = alpha
        self.beta = beta
        self.weight_range = weight_range
        self.top_k = top_k
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        print(f"Loading {self.model_name} on {self.device}...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)
        self.model = DistilBertModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")
    
    def _segment_text(self, text: str) -> List[str]:
        chinese_pattern = re.compile(r'[\u4e00-\u9fa5]+')
        words = []
        
        chinese_matches = chinese_pattern.findall(text)
        for match in chinese_matches:
            for i in range(len(match)):
                for j in range(i + 1, min(i + 5, len(match) + 1)):
                    words.append(match[i:j])
        
        english_pattern = re.compile(r'[a-zA-Z][a-zA-Z0-9]*')
        english_words = english_pattern.findall(text)
        words.extend(english_words)
        
        return words
    
    def _compute_word_frequencies(
        self, 
        corpus: List[str], 
        candidate_words: List[str]
    ) -> Dict[str, int]:
        word_counts = Counter()
        
        for text in corpus:
            segmented = self._segment_text(text)
            for word in segmented:
                word_counts[word] += 1
        
        freq_dict = {}
        for word in candidate_words:
            freq_dict[word] = word_counts.get(word, 0)
            
            variations = [
                word.lower(),
                word.upper(),
                word.capitalize()
            ]
            for var in variations:
                if var in word_counts and var != word:
                    freq_dict[word] += word_counts[var]
        
        return freq_dict
    
    def _get_embedding(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        return embedding[0]
    
    def _compute_corpus_embedding(self, corpus: List[str]) -> np.ndarray:
        sample_size = min(100, len(corpus))
        sampled_texts = np.random.choice(corpus, sample_size, replace=False)
        
        embeddings = []
        for text in sampled_texts:
            try:
                emb = self._get_embedding(text)
                embeddings.append(emb)
            except Exception as e:
                continue
        
        if not embeddings:
            raise ValueError("Failed to compute corpus embeddings")
        
        return np.mean(embeddings, axis=0)
    
    def _compute_semantic_similarities(
        self, 
        candidate_words: List[str],
        corpus_embedding: np.ndarray
    ) -> Dict[str, float]:
        similarities = {}
        
        for word in candidate_words:
            try:
                word_embedding = self._get_embedding(word)
                similarity = cosine_similarity(
                    word_embedding.reshape(1, -1),
                    corpus_embedding.reshape(1, -1)
                )[0][0]
                similarities[word] = float(similarity)
            except Exception as e:
                similarities[word] = 0.0
        
        return similarities
    
    def _compute_composite_score(
        self,
        freq: int,
        similarity: float,
        max_freq: int
    ) -> float:
        normalized_freq = math.log(freq + 1) / math.log(max_freq + 2) if max_freq > 0 else 0
        
        score = self.alpha * normalized_freq + self.beta * similarity
        return score
    
    def _normalize_weights(
        self, 
        scores: Dict[str, float],
        score_range: str
    ) -> Dict[str, float]:
        if not scores:
            return {}
        
        sorted_words = sorted(scores.keys(), key=lambda w: scores[w], reverse=True)
        sorted_scores = [scores[w] for w in sorted_words]
        
        min_score = min(sorted_scores)
        max_score = max(sorted_scores)
        
        normalized = {}
        
        if score_range == '-6-5':
            for i, word in enumerate(sorted_words):
                if max_score == min_score:
                    normalized[word] = -0.5
                else:
                    norm_val = (scores[word] - min_score) / (max_score - min_score)
                    normalized[word] = norm_val * 11 - 6
        else:
            for i, word in enumerate(sorted_words):
                if max_score == min_score:
                    normalized[word] = 50.5
                else:
                    norm_val = (scores[word] - min_score) / (max_score - min_score)
                    normalized[word] = norm_val * 99 + 1
        
        return normalized
    
    def distill(
        self,
        corpus_path: str,
        hotwords_path: str,
        output_path: Optional[str] = None
    ) -> Dict:
        print("Loading corpus...")
        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(corpus)} documents from corpus")
        
        print("Loading base hotwords...")
        with open(hotwords_path, 'r', encoding='utf-8') as f:
            candidate_words = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(candidate_words)} candidate hotwords")
        
        print("Computing word frequencies...")
        freq_dict = self._compute_word_frequencies(corpus, candidate_words)
        max_freq = max(freq_dict.values()) if freq_dict.values() else 0
        print(f"Max frequency: {max_freq}")
        
        print("Computing corpus topic embedding...")
        corpus_embedding = self._compute_corpus_embedding(corpus)
        
        print("Computing semantic similarities...")
        similarity_dict = self._compute_semantic_similarities(candidate_words, corpus_embedding)
        
        print("Computing composite scores...")
        composite_scores = {}
        for word in candidate_words:
            freq = freq_dict.get(word, 0)
            similarity = similarity_dict.get(word, 0.0)
            composite_scores[word] = self._compute_composite_score(freq, similarity, max_freq)
        
        sorted_words = sorted(
            composite_scores.keys(),
            key=lambda w: composite_scores[w],
            reverse=True
        )[:self.top_k]
        
        top_scores = {w: composite_scores[w] for w in sorted_words}
        
        print("Normalizing weights...")
        normalized_weights = self._normalize_weights(top_scores, self.weight_range)
        
        result = {
            'config': {
                'model_name': self.model_name,
                'alpha': self.alpha,
                'beta': self.beta,
                'weight_range': self.weight_range,
                'top_k': self.top_k
            },
            'corpus_stats': {
                'total_documents': len(corpus),
                'max_word_frequency': max_freq
            },
            'base_candidates': candidate_words,
            'word_frequencies': freq_dict,
            'semantic_similarities': similarity_dict,
            'composite_scores': composite_scores,
            'top_hotwords': [
                {
                    'word': word,
                    'frequency': freq_dict.get(word, 0),
                    'similarity': similarity_dict.get(word, 0.0),
                    'composite_score': composite_scores[word],
                    'normalized_weight': normalized_weights[word]
                }
                for word in sorted_words
            ]
        }
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"Results saved to {output_path}")
        
        return result
    
    def get_hotwords_for_asr(
        self,
        result: Dict,
        format_type: str = 'funasr'
    ) -> List[Tuple[str, float]]:
        hotwords = []
        for item in result['top_hotwords']:
            hotwords.append((item['word'], item['normalized_weight']))
        return hotwords


def main():
    parser = argparse.ArgumentParser(description='大模型知识蒸馏型热词适配器')
    parser.add_argument('--corpus', type=str, required=True, help='语料库文件路径')
    parser.add_argument('--hotwords', type=str, required=True, help='基础热词候选集文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出结果JSON文件路径')
    parser.add_argument('--model', type=str, default='distilbert-base-uncased', help='BERT模型名称')
    parser.add_argument('--alpha', type=float, default=0.5, help='词频权重系数')
    parser.add_argument('--beta', type=float, default=0.5, help='语义相似度权重系数')
    parser.add_argument('--weight_range', type=str, default='1-100', choices=['1-100', '-6-5'], help='权重范围')
    parser.add_argument('--top_k', type=int, default=10, help='输出Top-K热词')
    parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')
    
    args = parser.parse_args()
    
    distiller = HotwordDistiller(
        model_name=args.model,
        alpha=args.alpha,
        beta=args.beta,
        weight_range=args.weight_range,
        top_k=args.top_k,
        device=args.device
    )
    
    result = distiller.distill(
        corpus_path=args.corpus,
        hotwords_path=args.hotwords,
        output_path=args.output
    )
    
    print("\n" + "=" * 50)
    print("蒸馏结果 - Top-10 热词")
    print("=" * 50)
    
    for i, item in enumerate(result['top_hotwords'], 1):
        print(f"{i}. {item['word']}")
        print(f"   词频: {item['frequency']}")
        print(f"   语义相似度: {item['similarity']:.4f}")
        print(f"   综合得分: {item['composite_score']:.4f}")
        print(f"   归一化权重: {item['normalized_weight']:.2f}")
        print()
    
    hotwords_asr = distiller.get_hotwords_for_asr(result)
    print("\nFunASR 热词列表格式:")
    for word, weight in hotwords_asr:
        print(f"{word} {weight:.2f}")


if __name__ == '__main__':
    main()
