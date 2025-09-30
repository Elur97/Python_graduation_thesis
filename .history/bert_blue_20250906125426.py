import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score
import numpy as np

# BLEUスコア計算関数
def compute_bleu_scores(references, candidates):
    smoothie = SmoothingFunction().method4
    scores = [
        sentence_bleu([ref.split()], cand.split(), smoothing_function=smoothie)
        for ref, cand in zip(references, candidates)
    ]
    return scores, np.mean(scores)

# BERTScore計算関数
def compute_bertscore(candidates, references, lang="en"):
    P, R, F1 = score(candidates, references, lang=lang)
    return F1.tolist(), float(F1.mean())

# CSV読み込み
df = pd.read_csv("translations.csv")

references = df["reference"].astype(str).tolist()
translations = {
    "ChatGPT": df["chatgpt"].astype(str).tolist(),
    "Google" : df["google"].astype(str).tolist(),
    "DeepL"  : df["deepl"].astype(str).tolist()
}

# 結果を格納するリスト
results = []

# 各サービスごとにBLEUとBERTScoreを計算
for service, candidates in translations.items():
    bleu_scores, avg_bleu = compute_bleu_scores(references, candidates)
    bert_scores, avg_bert = compute_bertscore(candidates, references)
    results.append({
        "Service": service,
        "Avg_BLEU": avg_bleu,
        "Avg_BERT": avg_bert
    })

# データフレームに変換して表示
results_df = pd.DataFrame(results)
print(results_df)

# 文ごとの詳細スコアをCSV出力する場合
for service, candidates in translations.items():
    bleu_scores, _ = compute_bleu_scores(references, candidates)
    bert_scores, _ = compute_bertscore(candidates, references)
    df[f"{service}_BLEU"] = bleu_scores
    df[f"{service}_BERT"] = bert_scores

df.to_csv("translation_scores.csv", index=False)
print("文ごとのBLEU・BERTScoreを translation_scores.csv に出力しました。")
