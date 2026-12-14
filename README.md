# League of Legends – Real-Time Win Prediction

This project is a machine learning-based application designed to predict the outcome of League of Legends matches in real time. A neural network implemented in Python using PyTorch is trained on historical match data collected through the Riot Games API, utilizing Min-Max normalization and embedding layers for feature representation.

During a live match, the application retrieves and processes game data through the League of Legends Live Client API to continuously estimate each team's winning probability. The predictions and detailed player and team statistics are displayed through an Angular-based web interface connected to a Flask REST API.

The project was developed as part of my Computer Engineering bachelor's thesis.
