from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score
import pandas as pd

def compute_bleu(refs_list, cand, smoothing_fn):
    # refs_list は list of token lists（複数参照訳可）
    return sentence_bleu(refs_list, cand, smoothing_function=smoothing_fn)

def compute_bertscore(candidates, references, lang="en", batch_size=16):
    P, R, F1 = score(candidates, references, lang=lang, batch_size=batch_size)
    return F1.tolist(), float(F1.mean())

# CSV 読み込み
df = pd.read_csv("translations.csv")

# 各社の訳をリスト化
refs = df["reference"].astype(str).tolist()
chatgpt = df["chatgpt"].astype(str).tolist()
google = df["google"].astype(str).tolist()
deepl = df["deepl"].astype(str).tolist()

# BLEU スコア
smooth = SmoothingFunction().method4
bleu_chat = []
bleu_goog = []
bleu_deepl = []

for ref, c, g, d in zip(refs, chatgpt, google, deepl):
    # 複数参照訳があれば分割して list にする。ここでは “単一の参照訳” として扱っている
    ref_tokens = [ref.split()]
    bleu_chat.append(compute_bleu(ref_tokens, c.split(), smooth))
    bleu_goog.append(compute_bleu(ref_tokens, g.split(), smooth))
    bleu_deepl.append(compute_bleu(ref_tokens, d.split(), smooth))

avg_bleu_chat = sum(bleu_chat) / len(bleu_chat)
avg_bleu_goog = sum(bleu_goog) / len(bleu_goog)
avg_bleu_deepl = sum(bleu_deepl) / len(bleu_deepl)

print("Avg BLEU — ChatGPT:", avg_bleu_chat)
print("Avg BLEU — Google:", avg_bleu_goog)
print("Avg BLEU — DeepL:", avg_bleu_deepl)

# BERTScore
for service, cand_list in [("ChatGPT", chatgpt), ("Google", google), ("DeepL", deepl)]:
    f1_list, avg_f1 = compute_bertscore(cand_list, refs, lang="en")
    print(f"Avg BERTScore — {service}: {avg_f1:.4f}")
S