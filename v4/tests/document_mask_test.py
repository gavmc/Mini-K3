import torch

from config import ModelConfig
from model.model import MiniK3
from train import batch_loss
from util import document_boundaries, document_mask


def check_boundaries():
    x = torch.tensor([[7, 8, 3, 9], [3, 3, 8, 3]])
    cu_seqlens, doc_ids = document_boundaries(x)
    assert cu_seqlens.tolist() == [0, 2, 4, 5, 7, 8]
    assert doc_ids.tolist() == [[1, 1, 2, 2], [1, 2, 2, 3]]

    mask = document_mask(doc_ids)
    assert mask.shape == (2, 1, 4, 4)
    assert mask[0, 0].int().tolist() == [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 1, 1],
    ]


@torch.no_grad()
def check_no_eot(model, tst):
    shape = (2, 129, 6) if tst else (2, 129)
    x = torch.randint(6, 256, shape, device="cuda")
    loss, _ = batch_loss(model, x, tst=tst)
    unmasked, _ = model(x[:, :-1], x[:, 1:], tst=tst)
    torch.testing.assert_close(loss, unmasked, atol=0.001, rtol=0)


def check_isolation(model, tst):
    shape = (2, 128, 6) if tst else (2, 128)
    x = torch.randint(6, 256, shape, device="cuda")
    changed = x.clone()
    changed[0, :37] = 5

    if tst:
        x[0, 37, 2] = 3
        changed[0, 37, 2] = 3
        changed[0, 37, :2] = 5
    else:
        x[0, 37] = 3
        changed[0, 37] = 3

    cu_seqlens, doc_ids = document_boundaries(x)
    mask = document_mask(doc_ids)
    with torch.no_grad():
        other, _ = model(changed, tst=tst, cu_seqlens=cu_seqlens, attn_mask=mask)

    # The output weights are tied. Check the input activations directly.
    embeddings = []
    hook = model.embedding.register_forward_hook(lambda module, args, out: embeddings.append(out))
    logits, _ = model(x, tst=tst, cu_seqlens=cu_seqlens, attn_mask=mask)
    hook.remove()
    torch.testing.assert_close(logits[0, 37:], other[0, 37:])
    torch.testing.assert_close(logits[1], other[1])

    grad, = torch.autograd.grad(logits[0, 37:].float().square().mean(), embeddings[0])
    assert torch.isfinite(grad).all()
    assert grad[0, 37:].count_nonzero() > 0
    assert grad[0, :37].count_nonzero() == 0
    assert grad[1].count_nonzero() == 0
    if tst:
        assert grad[0, 37, :2].count_nonzero() == 0


def check_tst_loss(model):
    x = torch.randint(6, 256, (2, 65, 6), device="cuda")
    for i in range(6):
        x[0, i + 1, i] = 3
    x[1, -1, 1] = 3
    x[1, -1, 4] = 3

    loss, z_loss = batch_loss(model, x, tst=True)
    loss.backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all()

    # Average the token losses through the first EOT of each target bag.
    with torch.no_grad():
        inputs = x[:, :-1]
        cu_seqlens, doc_ids = document_boundaries(inputs)
        logits, _ = model(inputs, tst=True, cu_seqlens=cu_seqlens, attn_mask=document_mask(doc_ids))
        log_probs = logits.float().log_softmax(dim=-1)
        token_losses = -log_probs.gather(-1, x[:, 1:]).cpu()
        bag_losses = []
        for row, targets in zip(token_losses, x[:, 1:].tolist()):
            for values, bag in zip(row, targets):
                length = bag.index(3) + 1 if 3 in bag else len(bag)
                bag_losses.append(values[:length].mean())
        expected = torch.stack(bag_losses).mean()
        torch.testing.assert_close((loss - z_loss).cpu(), expected, atol=0.001, rtol=0)


if __name__ == "__main__":
    torch.manual_seed(0)
    check_boundaries()
    cfg = ModelConfig(layers=4, d_model=128, heads=2, d_head=64, d_ffn=256, dc=32, vocab_size=256)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for enabled in [False, True]:
            checkpoint = {"kda_attn": enabled, "mla_attn": enabled}
            model = MiniK3(cfg, checkpoint=checkpoint).cuda()
            for tst in [False, True]:
                check_no_eot(model, tst)
                check_isolation(model, tst)
            check_tst_loss(model)
            print(f"Document masking passed with checkpointing={enabled}")
