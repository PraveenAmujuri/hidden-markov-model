from flask import Flask, render_template, request
import numpy as np
from hmm import HMM

app = Flask(__name__)

A = np.array([[0.7, 0.3],
              [0.4, 0.6]])

B = np.array([[0.5, 0.4, 0.1],
              [0.1, 0.3, 0.6]])

pi = np.array([0.6, 0.4])

states = ["Sunny", "Rainy"]
observations = ["Walk", "Shop", "Clean"]

model = HMM(A, B, pi, states, observations)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    user_input = request.form["sequence"]
    obs = list(map(int, user_input.split()))

    # 🔥 generate dataset
    dataset = model.generate_dataset()

    # 🔥 train model
    model.train(dataset)

    # predict after training
    alpha = model.forward(obs)
    prob = alpha[-1].sum()

    states_seq = model.decode_states(model.viterbi(obs))
    obs_seq = model.decode_obs(obs)

    dataset_decoded = [model.decode_obs(seq) for seq in dataset]

    return render_template("result.html",
                           observations=obs_seq,
                           probability=prob,
                           states=states_seq,
                           dataset=dataset_decoded)


if __name__ == "__main__":
    app.run(debug=True)