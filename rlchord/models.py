"""Network architectures, identical to the official implementation
(model/*.py in Tayjsl97/RL-Chord) so that parameter names/shapes match and
official checkpoints can be loaded directly.

All models are time-major: state is (T, B, F).
state layout (177): cond_p 8 | cond_d 8 | cond_b 8 | note onehot 49+12+72 | prev chord 20
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _MelodyEncoder(nn.Module):
    """shared input block of CLSTM / DQN / PG / PPO."""

    def __init__(self, condition_window=8, input_size=64, hidden_size=512, n_layers=2):
        super().__init__()
        self.condition_window = condition_window
        self.p_embedding = nn.Embedding(49, 6)
        self.d_embedding = nn.Embedding(12, 4)
        self.b_embedding = nn.Embedding(72, 8)
        self.fc_embedding = nn.Linear(18 * condition_window, 16)
        self.fc_t = nn.Linear(133, 16)
        self.input_linear = nn.Linear(124, 64)
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers)

    def encode(self, state, hidden=None):
        cond, note, prev = torch.split(state, [24, 133, 20], dim=-1)
        cond = cond.long()
        cp, cd, cb = torch.split(cond, [8, 8, 8], dim=-1)
        emb = torch.cat((self.p_embedding(cp), self.d_embedding(cd), self.b_embedding(cb)), -1)
        emb = emb.view(emb.shape[0], emb.shape[1], -1)
        emb = self.fc_embedding(emb)
        b_note = note[..., 61:]
        note_t = self.fc_t(note)
        x = torch.cat((prev, b_note, emb, note_t), -1)
        x = self.input_linear(x)
        return self.lstm(x, hidden)


class CLSTM(_MelodyEncoder):
    """Melody-conditional LSTM with multi-hot chord output (CLSTM-MH)."""

    def __init__(self, condition_window=8, input_size=64, hidden_size=512, chord_num=None, n_layers=2):
        super().__init__(condition_window, input_size, hidden_size, n_layers)
        self.output_1 = nn.Linear(hidden_size, 1)
        self.output_2 = nn.Linear(hidden_size, 2)
        self.output_4 = nn.Linear(hidden_size, 4)
        self.output_13 = nn.Linear(hidden_size, 13)

    def forward(self, state, hidden=None):
        h, hidden = self.encode(state, hidden)
        return (torch.sigmoid(self.output_1(h)), F.log_softmax(self.output_2(h), -1),
                F.log_softmax(self.output_4(h), -1), F.log_softmax(self.output_13(h), -1), hidden)

    act = forward


PG_Chord = CLSTM  # identical architecture in the official code


class BLSTM(nn.Module):
    """Bidirectional LSTM baseline (BLSTM-MH): melody window only, no
    previous-chord feedback."""

    def __init__(self, condition_window=8, input_size=64, hidden_size=512, chord_num=None, n_layers=2):
        super().__init__()
        self.p_embedding = nn.Embedding(49, 6)
        self.d_embedding = nn.Embedding(12, 4)
        self.b_embedding = nn.Embedding(72, 8)
        self.fc_embedding = nn.Linear(18 * condition_window, 64)
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers, bidirectional=True)
        self.output_1 = nn.Linear(hidden_size * 2, 1)
        self.output_2 = nn.Linear(hidden_size * 2, 2)
        self.output_4 = nn.Linear(hidden_size * 2, 4)
        self.output_13 = nn.Linear(hidden_size * 2, 13)

    def forward(self, cond, hidden=None):
        cond = cond.long()
        cp, cd, cb = torch.split(cond, [8, 8, 8], dim=-1)
        emb = torch.cat((self.p_embedding(cp), self.d_embedding(cd), self.b_embedding(cb)), -1)
        emb = emb.view(emb.shape[0], emb.shape[1], -1)
        h, hidden = self.lstm(self.fc_embedding(emb), hidden)
        return (torch.sigmoid(self.output_1(h)), F.log_softmax(self.output_2(h), -1),
                F.log_softmax(self.output_4(h), -1), F.log_softmax(self.output_13(h), -1), hidden)


class MutualChord(nn.Module):
    """Chord-only LM p(c_t | c_<t, bar position) used for the mutual-information
    reward (official Mutual_Chord)."""

    def __init__(self, input_size=64, hidden_size=512, n_layers=2):
        super().__init__()
        self.input_linear = nn.Linear(92, 64)
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers)
        self.output_1 = nn.Linear(hidden_size, 1)
        self.output_2 = nn.Linear(hidden_size, 2)
        self.output_4 = nn.Linear(hidden_size, 4)
        self.output_13 = nn.Linear(hidden_size, 13)

    def forward(self, state_c, hidden=None):
        h, hidden = self.lstm(self.input_linear(state_c), hidden)
        return (torch.sigmoid(self.output_1(h)), F.log_softmax(self.output_2(h), -1),
                F.log_softmax(self.output_4(h), -1), F.log_softmax(self.output_13(h), -1), hidden)


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=0.2):
        super().__init__()
        self.in_features, self.out_features, self.std_init = in_features, out_features, std_init
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))
        self.reset_parameters()
        self.reset_noise()

    def forward(self, x):
        if self.training:
            return F.linear(x, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                            self.bias_mu + self.bias_sigma * self.bias_epsilon)
        return F.linear(x, self.weight_mu, self.bias_mu)

    def reset_parameters(self):
        r = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-r, r)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-r, r)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    @staticmethod
    def _scale_noise(size):
        x = torch.randn(size)
        return x.sign().mul(x.abs().sqrt())

    def reset_noise(self):
        ei, eo = self._scale_noise(self.in_features), self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(eo.ger(ei))
        self.bias_epsilon.copy_(self._scale_noise(self.out_features))


class DQN_Chord(_MelodyEncoder):
    """Dueling + Noisy DQN with four factorised heads (official DQN_Chord)."""

    def __init__(self, condition_window=8, input_size=64, hidden_size=512, n_layers=2):
        super().__init__(condition_window, input_size, hidden_size, n_layers)
        for k, n in (("1", 1), ("2", 2), ("4", 4), ("13", 13)):
            setattr(self, f"noisy_value{k}1", NoisyLinear(hidden_size, 128))
            setattr(self, f"noisy_value{k}2", NoisyLinear(128, 1))
            setattr(self, f"noisy_advantage{k}1", NoisyLinear(hidden_size, 128))
            setattr(self, f"noisy_advantage{k}2", NoisyLinear(128, n))

    def _head(self, h, k, per_step):
        adv = getattr(self, f"noisy_advantage{k}2")(F.relu(getattr(self, f"noisy_advantage{k}1")(h)))
        val = getattr(self, f"noisy_value{k}2")(F.relu(getattr(self, f"noisy_value{k}1")(h)))
        # The official code subtracts adv.mean() over the *whole* tensor it is
        # given: the full (T,B,n) sequence in act(), but a single (1,B,n) step
        # inside the DQN update loop.  per_step=True reproduces the latter.
        m = adv.mean(dim=(1, 2), keepdim=True) if per_step else adv.mean()
        return val + adv - m

    def forward(self, state, hidden=None, per_step=False):
        h, hidden = self.encode(state, hidden)
        return (self._head(h, "1", per_step), self._head(h, "2", per_step),
                self._head(h, "4", per_step), self._head(h, "13", per_step), hidden)

    def act(self, state, hidden=None):
        q1, q2, q4, q13, hidden = self.forward(state, hidden)
        return torch.sigmoid(q1), F.log_softmax(q2, -1), F.log_softmax(q4, -1), F.log_softmax(q13, -1), hidden

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


class CLSTM_OH(nn.Module):
    """CLSTM with one-hot chord representation (official CLSTM_Chord_OH);
    state = cond 24 | note 133 | previous chord one-hot (chord_num)."""

    def __init__(self, condition_window=8, input_size=64, hidden_size=512, chord_num=116, n_layers=2):
        super().__init__()
        self.chord_num = chord_num
        self.p_embedding = nn.Embedding(49, 6)
        self.d_embedding = nn.Embedding(12, 4)
        self.b_embedding = nn.Embedding(72, 8)
        self.fc_embedding = nn.Linear(18 * condition_window, 16)
        self.fc_t = nn.Linear(133, 16)
        self.input_linear = nn.Linear(chord_num + 104, 64)
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers)
        self.output_fc = nn.Linear(hidden_size, chord_num)

    def forward(self, state, hidden=None):
        cond, note, prev = torch.split(state, [24, 133, self.chord_num], dim=-1)
        cp, cd, cb = torch.split(cond.long(), [8, 8, 8], dim=-1)
        emb = torch.cat((self.p_embedding(cp), self.d_embedding(cd), self.b_embedding(cb)), -1)
        emb = self.fc_embedding(emb.view(emb.shape[0], emb.shape[1], -1))
        x = torch.cat((prev, note[..., 61:], emb, self.fc_t(note)), -1)
        h, hidden = self.lstm(self.input_linear(x), hidden)
        return F.log_softmax(self.output_fc(h), -1), hidden


class BLSTM_OH(nn.Module):
    """BLSTM baseline with one-hot chords (official BLSTM_Chord_OH) - the
    "BLSTM w/ OH" baseline of Table VII."""

    def __init__(self, condition_window=8, input_size=64, hidden_size=512, chord_num=116, n_layers=2):
        super().__init__()
        self.p_embedding = nn.Embedding(49, 6)
        self.d_embedding = nn.Embedding(12, 4)
        self.b_embedding = nn.Embedding(72, 8)
        self.fc_embedding = nn.Linear(18 * condition_window, 64)
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers, bidirectional=True)
        self.output_fc = nn.Linear(hidden_size * 2, chord_num)

    def forward(self, cond, hidden=None):
        cp, cd, cb = torch.split(cond.long(), [8, 8, 8], dim=-1)
        emb = torch.cat((self.p_embedding(cp), self.d_embedding(cd), self.b_embedding(cb)), -1)
        h, hidden = self.lstm(self.fc_embedding(emb.view(emb.shape[0], emb.shape[1], -1)), hidden)
        return F.log_softmax(self.output_fc(h), -1), hidden


MODELS = {"CLSTM": CLSTM, "BLSTM": BLSTM, "DQN": DQN_Chord, "PG": PG_Chord, "Mutual": MutualChord,
          "CLSTM_OH": CLSTM_OH, "BLSTM_OH": BLSTM_OH}


def build(name, hidden_size=512, chord_num=116):
    if name == "Mutual":
        return MutualChord(64, hidden_size)
    if name.endswith("_OH"):
        return MODELS[name](8, 64, hidden_size, chord_num)
    return MODELS[name](8, 64, hidden_size)
