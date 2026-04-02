# Hidden Markov Model (HMM) Implementation

This project focuses on the implementation of a **Hidden Markov Model (HMM)** for sequential data modeling and hidden state prediction. HMM is a statistical model widely used in **Natural Language Processing (NLP)**, speech recognition, and time-series analysis.

---

## 📌 Overview

A Hidden Markov Model consists of:
- A set of **hidden states** that are not directly observable  
- A set of **observable outputs (emissions)**  
- **Transition probabilities** between states  
- **Emission probabilities** mapping states to observations  

Given an observation sequence, the goal is to determine the most probable sequence of hidden states.

---

## 🧠 NLP Relevance

HMMs are commonly used in NLP tasks such as:
- **Part-of-Speech (POS) Tagging**  
- **Named Entity Recognition (NER)**  
- **Speech-to-Text Modeling**  

In such applications:
- Words → Observations  
- Linguistic tags → Hidden states  

This project demonstrates the same concept using a simplified domain.

---

## ⚙️ Algorithms Used

### 1. Forward Algorithm
Computes the probability of an observation sequence given the model parameters using dynamic programming.

### 2. Viterbi Algorithm
Determines the most probable sequence of hidden states for a given observation sequence.

### 3. Baum-Welch Algorithm
An Expectation-Maximization (EM) based algorithm used to train the HMM by updating transition and emission probabilities from data.

---

## 📊 Model Configuration

- **Hidden States:** Sunny, Rainy  
- **Observations:** Walk, Shop, Clean  
- **Sequence Length:** 10  
- **Dataset:** Generated synthetically using model probabilities  

---

## 🖥️ System Design

The system integrates:
- **Backend:** Python with Flask for handling requests and model execution  
- **Frontend:** HTML and CSS for user interaction  
- **Core Logic:** HMM implementation including training and inference  

---

## 📸 Screenshots

### Input Page
![Input Page](images/input.png)

### Result Page
![Result Page](images/result.png)

---

## 📊 Example

**Input Sequence:**  
0 1 2  

**Mapped Observations:**  
Walk, Shop, Clean  

**Predicted Hidden States:**  
Sunny, Sunny, Rainy  
