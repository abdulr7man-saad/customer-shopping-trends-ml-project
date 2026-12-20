# Customer Shopping Trends | From Raw Data to a Neural Network

Team mini-project (Level 4, Project 1). One notebook, five sections, one pipeline: **clean -> explore -> engineer features -> train a first model -> neural network + evaluation**.

**Repository:** https://github.com/abdulr7man-saad/customer-shopping-trends-ml-project

**Dataset:** [Customer Shopping Trends](https://www.kaggle.com/datasets/iamsouravbanerjee/customer-shopping-trends-dataset) (Kaggle) - 3,900 customers, 19 columns.

## Team

| Section | Topic | Student | ID |
|---|---|---|---|
| 1 | Data Cleaning | Ziad Tarek Ibrahim | 512394320 |
| 2 | EDA & Data Visualization | Abdulrhman Saad Abdelkader | 512394520 |
| 3 | Feature Engineering & Encoding | Malak Hussien Abdelshahed | 512395932 |
| 4 | Machine Learning (Linear Regression) | Joudie Essam Abdelfattah | 512394132 |
| 5A | Neural Network (MLP) | Nouran Mohamed Reda | 512395238 |
| 5B | Evaluation & GitHub | Nada Hayman Mahmoud | 512395199 |

## What is inside

| File | Purpose |
|---|---|
| `Project1_Customer_Shopping_Trends.ipynb` | the full notebook, all outputs saved |
| `section5_neural_network.py` | complete runnable code of Section 5 |
| `make_practice_data.py` | builds the practice file (see note below) |
| `shopping_trends.csv` | original Kaggle file (never modified) |
| `customer_shopping_raw_practice.csv` | Kaggle data + problems added on purpose |
| `customer_shopping_cleaned_section2.csv` | output of Section 1 |
| `customers_feature_engineered_section3.csv` | output of Section 3 (before encoding) |
| `customers_encoded_section3.csv` | output of Section 3 (model-ready, all numeric) |
| `customer_shopping_simple_clean.csv` | input of Section 5 (Age, Review Rating, Purchase Amount) |

## How to run

**Jupyter / local**

```bash
pip install -r requirements.txt
jupyter notebook Project1_Customer_Shopping_Trends.ipynb     # Run all
python section5_neural_network.py                            # Section 5 only
```

**Google Colab:** upload the notebook and the CSV files to the session (Files panel), then *Runtime -> Run all*.

## Note about the practice file

The original Kaggle file is already clean (0 missing values, 0 duplicates), so there is nothing to clean in it. Like the instructor's practice file, we created a **practice version** with problems added on purpose and with a fixed random seed (`make_practice_data.py`): missing values, the text "unknown" inside Age, inconsistent Gender spelling, and 80 duplicate rows. Section 1 detects and fixes all of them. The original file is untouched.

## Results (honest summary)

- **EDA:** customers are spread evenly across ages and prices; no numeric column is related to another (all |r| < 0.04). `Discount Applied` and `Promo Code Used` are identical, so one was dropped.
- **Linear Regression (Age -> Purchase Amount):** MAE about 21 USD, R2 about 0. No better than always predicting the average.
- **Neural network (High vs Low spending, threshold 60 USD):** test accuracy 52.4%, majority-class baseline 50.3%, so the model is barely better than always guessing the most common class.
- **Conclusion:** in this dataset the customer information does not explain how much they spend, so no model (linear, forest or neural network) is useful here. The value of the project is the full workflow and judging models against a baseline instead of trusting accuracy alone.
