from src.data_utils.query import Query
import matplotlib.pyplot as plt
import torch

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool]):
    return sum(relevancies) / len(relevancies)

def calculateReciprocalRank(relevancies: list[bool]):
    for rank, is_relevant in enumerate(relevancies, start=1):
        if is_relevant:
            return 1 / rank
    return 0

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    #scores = {'recall': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    total_reciprocal_rank = 0
    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        total_reciprocal_rank += calculateReciprocalRank(relevancies[i])
    
    #scores['recall'] = total_recall / n_queries

    scores = {
        'recall': total_recall/n_queries,
        'precision': total_precision/n_queries,
        'mrr': total_reciprocal_rank/n_queries
    }

    return scores


def plotLoss(losses: list[float], path: str):
    epochs = range(1, len(losses) + 1)
    plt.figure()
    plt.plot(epochs, losses)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("DPR training loss")
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def plotAttention(encoder, tokenizer, text: str, path: str, layer: int = -1):
    encoder.eval()
    with torch.no_grad():
        ids, mask = tokenizer.encode([text])
        encoder(ids, mask)

    tokens = tokenizer.tokenizer.convert_ids_to_tokens(ids[0].tolist())
    attention = encoder.attention_layers[layer].last_attention[0].cpu().numpy()  # heads x tokens x tokens
    n_heads = attention.shape[0]
    layer_number = layer % len(encoder.attention_layers) + 1

    fig, axes = plt.subplots(1, n_heads, figsize=(5 * n_heads, 5), squeeze=False)
    for head in range(n_heads):
        ax = axes[0][head]
        image = ax.imshow(attention[head], cmap="viridis", vmin=0, vmax=attention.max())
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90)
        ax.set_yticklabels(tokens)
        ax.set_xlabel("Attends to")
        ax.set_title(f"Head {head + 1}")
    fig.colorbar(image, ax=axes, fraction=0.02, pad=0.02)
    fig.suptitle(f"Attention weights, layer {layer_number}")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()