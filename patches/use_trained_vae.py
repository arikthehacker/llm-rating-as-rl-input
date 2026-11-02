"""F-vaeinit: the trained autoencoder is the one used in the reward. Published code: after loading vae_model.h5 it runs
tf.compat.v1.global_variables_initializer() in a new session, which re-initializes the autoencoder's weights too, so
the reward uses a randomly initialized network. Fix: reload the saved weights after the
initializer, and print a check that the weights now equal the saved file."""


def patch(src):
    a = "            sess.run(tf.compat.v1.global_variables_initializer())\n"
    assert src.count(a) >= 1, src.count(a)
    i = src.index(a)     # the live train_wrapper comes before the dead copy inside a string
    new = (a + "            vae.load_weights('vae_model.h5')   # FIX F-vaeinit\n"
               "            _ref = load_model('vae_model.h5', custom_objects={'Sampling': Sampling}, compile=False)\n"
               "            print('VAEINIT_CHECK max|w - saved| =', max(float(np.abs(_x - _y).max()) for _x, _y in "
               "zip(vae.get_weights(), _ref.get_weights())))\n")
    return src[:i] + new + src[i + len(a):]
