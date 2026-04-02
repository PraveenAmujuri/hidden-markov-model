import numpy as np
import os

class HMM:
    def __init__(self, A, B, pi, state_names, obs_names):
        self.A = A
        self.B = B
        self.pi = pi
        self.state_names = state_names
        self.obs_names = obs_names

    # -------- NORMALIZE (IMPORTANT FIX) --------
    def normalize(self):
        self.A = self.A / self.A.sum(axis=1, keepdims=True)
        self.B = self.B / self.B.sum(axis=1, keepdims=True)
        self.pi = self.pi / self.pi.sum()

    # -------- FORWARD --------
    def forward(self, obs):
        N = len(self.A)
        T = len(obs)
        alpha = np.zeros((T, N))

        alpha[0] = self.pi * self.B[:, obs[0]]

        for t in range(1, T):
            for j in range(N):
                alpha[t][j] = sum(alpha[t-1] * self.A[:, j]) * self.B[j][obs[t]]

        return alpha

    # -------- BACKWARD --------
    def backward(self, obs):
        N = len(self.A)
        T = len(obs)
        beta = np.zeros((T, N))

        beta[T-1] = 1

        for t in range(T-2, -1, -1):
            for i in range(N):
                beta[t][i] = sum(self.A[i] * self.B[:, obs[t+1]] * beta[t+1])

        return beta

    # -------- VITERBI --------
    def viterbi(self, obs):
        N = len(self.A)
        T = len(obs)

        delta = np.zeros((T, N))
        psi = np.zeros((T, N), dtype=int)

        delta[0] = self.pi * self.B[:, obs[0]]

        for t in range(1, T):
            for j in range(N):
                probs = delta[t-1] * self.A[:, j]
                psi[t][j] = np.argmax(probs)
                delta[t][j] = max(probs) * self.B[j][obs[t]]

        states = [np.argmax(delta[T-1])]
        for t in range(T-1, 0, -1):
            states.insert(0, psi[t][states[0]])

        return states

    # -------- DECODE --------
    def decode_states(self, states):
        return [self.state_names[s] for s in states]

    def decode_obs(self, obs):
        return [self.obs_names[o] for o in obs]

    # -------- DATASET --------

    # -------- DATASET (AUTO SAVE / LOAD) --------
    def generate_dataset(self, num_sequences=1000, length=10):
        filename = "dataset.npy"

        # 🔥 If dataset already exists → load it
        if os.path.exists(filename):
            dataset = np.load(filename, allow_pickle=True)
            return dataset.tolist()

        # 🔥 Else → generate dataset
        dataset = []

        for _ in range(num_sequences):
            seq = []
            state = np.random.choice(len(self.pi), p=self.pi)

            for _ in range(length):
                obs = np.random.choice(len(self.obs_names), p=self.B[state])
                seq.append(obs)
                state = np.random.choice(len(self.pi), p=self.A[state])

            dataset.append(seq)

        # 🔥 Save dataset for future use
        np.save(filename, np.array(dataset, dtype=object))

        return dataset

    # -------- TRAIN --------
    def train(self, sequences, n_iter=5):
        N = len(self.A)
        M = len(self.B[0])

        for _ in range(n_iter):
            A_num = np.zeros((N, N))
            A_den = np.zeros(N)
            B_num = np.zeros((N, M))
            B_den = np.zeros(N)
            pi_new = np.zeros(N)

            for obs in sequences:
                T = len(obs)

                alpha = self.forward(obs)
                beta = self.backward(obs)

                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True)

                xi = np.zeros((T-1, N, N))
                for t in range(T-1):
                    denom = np.sum(alpha[t] * self.A * self.B[:, obs[t+1]] * beta[t+1])
                    if denom == 0:
                        denom = 1e-6

                    for i in range(N):
                        for j in range(N):
                            xi[t][i][j] = (
                                alpha[t][i]
                                * self.A[i][j]
                                * self.B[j][obs[t+1]]
                                * beta[t+1][j]
                                / denom
                            )

                pi_new += gamma[0]

                for t in range(T-1):
                    A_num += xi[t]
                    A_den += gamma[t]

                for t in range(T):
                    B_num[:, obs[t]] += gamma[t]
                    B_den += gamma[t]

            # avoid zero division
            A_den[A_den == 0] = 1e-6
            B_den[B_den == 0] = 1e-6

            self.pi = pi_new / pi_new.sum()
            self.A = A_num / A_den[:, None]
            self.B = B_num / B_den[:, None]

            
            self.normalize()