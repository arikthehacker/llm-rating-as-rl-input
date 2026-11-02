"""F-init: the Q-network's output layer starts small (weights normal with std 0.01, bias 0). Published code draws
both from a standard normal (std 1), so with few updates each run's outcome is mostly set by the random draw of the
output bias: flag everything, flag nothing, or in between."""


def patch(src):
    a = "            self.weights = {'out': tf.Variable(tf.compat.v1.random_normal([n_hidden_dim, action_space_n]))}\n"
    b = "            self.biases = {'out': tf.Variable(tf.compat.v1.random_normal([action_space_n]))}\n"
    assert src.count(a) == 1 and src.count(b) == 1, (src.count(a), src.count(b))
    src = src.replace(a, "            self.weights = {'out': tf.Variable(tf.compat.v1.random_normal([n_hidden_dim, action_space_n], "
                         "stddev=0.01))}   # FIX F-init\n")
    return src.replace(b, "            self.biases = {'out': tf.Variable(tf.zeros([action_space_n]))}   # FIX F-init\n")
