"""F-vae: the autoencoder is trained on the same kind of input it is scored on. Published code: it trains on
standardized windows of raw values from normal-data/ (all 67 series, test included) but is scored on windows of
per-series min-max values. Fixed: windows of per-series min-max values (scaled exactly as env.py does) from the
training series only (same sorted order and 0.9 split as the agent), skipping windows that contain a labeled
anomaly, no extra standardization."""


def patch(src):
    a = ("    x_train = load_normal_data(data_directory, n_steps)\n"
         "    vae, _ = build_vae(original_dim, latent_dim, intermediate_dim)\n")
    assert src.count(a) >= 1, src.count(a)
    new = ("    # FIX F-vae\n"
           "    _a1 = os.path.join(current_dir, 'ydata-labeled-time-series-anomalies-v1_0', 'A1Benchmark')\n"
           "    _files = sorted(os.path.join(_a1, f) for f in os.listdir(_a1) if f.endswith('.csv'))\n"
           "    import pandas as _pd, sklearn.preprocessing as _skp   # local names: train_wrapper rebinds pd later\n"
           "    _wins = []\n"
           "    for _i, _f in enumerate(_files):\n"
           "        if _i > len(_files) * validation_separate_ratio:\n"
           "            continue\n"
           "        _df = _pd.read_csv(_f, usecols=[1, 2], header=0, names=['value', 'anomaly']).astype(np.float32)\n"
           "        _v = _skp.MinMaxScaler().fit_transform(_df[['value']]).ravel()\n"
           "        _y = _df['anomaly'].values\n"
           "        for _k in range(len(_v) - n_steps + 1):\n"
           "            if _y[_k:_k + n_steps].sum() == 0:\n"
           "                _wins.append(_v[_k:_k + n_steps])\n"
           "    x_train = np.array(_wins, dtype=np.float32)\n"
           "    vae, _ = build_vae(original_dim, latent_dim, intermediate_dim)\n")
    i = src.index(a)     # the live train_wrapper comes before the dead copy inside a string
    src = src[:i] + new + src[i + len(a):]
    if "import sklearn.preprocessing" not in src:
        src = "import sklearn.preprocessing\n" + src
    return src
