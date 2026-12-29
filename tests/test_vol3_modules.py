"""Unit tests for Volume III pure-NumPy deep learning, representation, ODE, STGNN & FM modules."""

from __future__ import annotations

import numpy as np

from modernforecast.dl import (
    DLinearForecaster,
    NeuralODEForecaster,
    PatchAttentionForecaster,
    RevIN,
    STGNNForecaster,
    TS2VecEncoder,
    TSMixerForecaster,
)
from modernforecast.foundation import (
    ChronosConformal,
    FoundationRouter,
    GIFTEvalEntry,
    GIFTEvalScorecard,
    MeanScaleTokenizer,
    PatchSequenceTokenizer,
)


def test_revin_exact_inversion_and_dlinear_conformal() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(50.0, 12.0, size=(10, 24, 2))
    rev = RevIN()
    z, mu, sd = rev.normalize(x)
    recon = rev.denormalize(z, mu, sd)
    assert np.max(np.abs(recon - x)) < 1e-10

    t = np.arange(180, dtype=float)
    y = 100.0 + 0.5 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.2, size=180)
    dl = DLinearForecaster(context_len=24, moving_avg=5, alpha=1.0).fit(y[:168])
    out = dl.forecast(h=12, level=[80, 95])
    assert out.predictions.shape == (12,)
    assert np.all(out.lower[95] <= out.lower[80] + 1e-9)
    assert np.all(out.lower[80] <= out.predictions + 1e-9)
    assert np.all(out.predictions <= out.upper[80] + 1e-9)
    assert np.all(out.upper[80] <= out.upper[95] + 1e-9)
    mae = float(np.mean(np.abs(y[168:] - out.predictions)))
    assert mae < 4.0


def test_tsmixer_and_patch_attention_pure_numpy() -> None:
    rng = np.random.default_rng(11)
    t = np.arange(180, dtype=float)
    y1 = 80.0 + 0.3 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, size=180)
    y2 = 40.0 + 0.1 * t + 6.0 * np.cos(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, size=180)
    Y = np.column_stack([y1, y2])

    tsm = TSMixerForecaster(context_len=24, hidden_dim=24, epochs=35, seed=11).fit(Y[:168])
    out_m = tsm.forecast(h=12, level=[80, 90])
    assert out_m.predictions.shape == (12,)
    assert np.all(out_m.lower[90] <= out_m.upper[90])
    assert float(np.mean(np.abs(y1[168:] - out_m.predictions))) < 6.0

    pat = PatchAttentionForecaster(context_len=32, patch_len=8, stride=4, d_model=16, n_heads=4, seed=11).fit(y1[:168])
    out_p = pat.forecast(h=12, level=[80, 90])
    assert pat.n_patches == 7
    assert pat.last_attention_weights_ is not None
    assert pat.last_attention_weights_.shape == (4, 7, 7)
    assert np.allclose(np.sum(pat.last_attention_weights_, axis=-1), 1.0, atol=1e-9)
    assert float(np.mean(np.abs(y1[168:] - out_p.predictions))) < 6.0


def test_ts2vec_contrastive_encoder_non_collapse() -> None:
    rng = np.random.default_rng(19)
    t = np.arange(64, dtype=float)
    panel = np.vstack([
        np.sin(2.0 * np.pi * t / 12.0 + 0.2 * i) + rng.normal(0.0, 0.15, size=64)
        for i in range(12)
    ])
    enc = TS2VecEncoder(embedding_dim=12, epochs=20, seed=19).fit(panel)
    emb = enc.encode(panel, pool="mean")
    assert emb.shape == (12, 12)
    assert len(enc.loss_history_) == 20
    assert enc.effective_rank(emb) >= 3.0


def test_neural_ode_irregular_and_stgnn_graph() -> None:
    rng = np.random.default_rng(23)
    # Irregularly sampled timestamps
    dt = rng.uniform(0.3, 1.7, size=140)
    t = np.cumsum(dt)
    y = 20.0 + 5.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 0.4, size=t.size)
    ode = NeuralODEForecaster(latent_dim=8, seed=23).fit(t[:120], y[:120])
    out = ode.forecast(t[120:130], level=[80, 90])
    assert out.predictions.shape == (10,)
    assert np.all(out.lower[90] <= out.lower[80] + 1e-9)
    assert np.all(out.upper[80] <= out.upper[90] + 1e-9)

    # 4-node ring graph spatio-temporal panel
    T_g, N_g = 150, 4
    A = np.array([
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ], dtype=float)
    Y_g = np.zeros((T_g, N_g), dtype=float)
    for k in range(1, T_g):
        Y_g[k] = 0.55 * Y_g[k - 1] + 0.18 * (A @ Y_g[k - 1]) / 2.0 + rng.normal(0.0, 0.5, size=N_g)
    st = STGNNForecaster(lags=(1, 2, 3), diffusion_hops=2).fit(Y_g[:138], A)
    preds_all, out_n0 = st.forecast(h=6, level=[80, 90], node_idx=0)
    assert preds_all.shape == (6, 4)
    assert out_n0.predictions.shape == (6,)
    assert np.all(out_n0.lower[90] <= out_n0.upper[90])


def test_foundation_tokenizers_gifteval_and_router() -> None:
    rng = np.random.default_rng(31)
    y = 100.0 + 15.0 * np.sin(2.0 * np.pi * np.arange(120) / 12.0) + rng.normal(0.0, 1.0, size=120)

    tok = MeanScaleTokenizer(n_bins=4096, bound=15.0)
    ids, scale = tok.encode(y)
    recon = tok.decode(ids, scale)
    assert float(np.mean(np.abs(y - recon))) < 0.5
    assert tok.token_entropy_bits(ids) > 4.0

    ptok = PatchSequenceTokenizer(patch_len=16, output_patch_len=32)
    patches, pmask, cmask = ptok.patchify(y[:50])
    assert patches.shape == (4, 16)
    assert int(np.sum(pmask)) == 14
    assert cmask.shape == (4, 4) and cmask[0, 1] and not cmask[1, 0]
    assert ptok.autoregressive_decode_steps(48) == 2

    # GIFT-Eval scorecard excludes contaminated cells strictly
    sc = GIFTEvalScorecard([
        GIFTEvalEntry("retail_wk", "W", 12, 0.80, 1.00, 0.75, 1.00, False),
        GIFTEvalEntry("energy_hr", "H", 24, 0.90, 1.00, 0.85, 1.00, False),
        GIFTEvalEntry("leaked_ds", "D", 14, 0.10, 1.00, 0.10, 1.00, True),
    ]).summarize(exclude_contaminated=True)
    assert sc["n_clean"] == 2 and sc["n_contaminated"] == 1
    assert abs(sc["gmean_rel_mase"] - np.sqrt(0.80 * 0.90)) < 1e-9

    # ChronosConformal with injectable predictor + FoundationRouter
    def mock_fm(ctx: np.ndarray, h: int) -> np.ndarray:
        return np.repeat(ctx[-12:][:h][None, :], 16, axis=0) + rng.normal(0.0, 0.5, size=(16, h))

    cc = ChronosConformal(predictor=mock_fm, min_context=24, n_cal_origins=24).fit(y[:108])
    fc = cc.forecast(h=6, level=[80, 90])
    assert fc.predictions.shape == (6,)
    assert np.all(fc.lower[90] <= fc.upper[90])

    router = FoundationRouter(min_history_for_dl=48, min_fva=0.02, dm_alpha=0.05)
    dec = router.evaluate_route(
        y_prefix=y[:96],
        y_val_true=y[96:120],
        pred_baseline=np.full(24, y[95]),
        pred_foundation=y[84:108],
        h=1,
        season_length=12,
    )
    assert dec.promote_foundation is True
    assert dec.selected_tier == "FoundationZeroShot"
