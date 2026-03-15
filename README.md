# Customer Churn Prediction

## What This Project Does

This project predicts which customers might stop using a service. Companies can use this to reach out to at-risk customers before they leave.

## How It Works

I built several machine learning models that learn from customer data. The models look at things like:

- How long someone has been a customer
- What type of contract they have
- How much they pay each month
- Whether they've had problems or complaints
- How often they use the service

The model then gives each customer a score showing how likely they are to leave.

## The Data

I created a sample dataset with 10,000 customers. Each customer has information about their account, usage patterns, and whether they ended up leaving.

## What I Built

1. **Data Processing** - Cleaned up the data and fixed any issues
2. **Feature Engineering** - Created new information from the existing data
3. **Model Training** - Tested four different approaches
4. **Comparison** - Found the best performing model
5. **Analysis** - Identified what factors matter most

## Results

| Model | How Well It Works |
|-------|------------------|
| Gradient Boosting | 75.2% accurate |
| Random Forest | 75.4% accurate |
| Decision Tree | 74.5% accurate |
| Logistic Regression | 75.3% accurate |

The Gradient Boosting model performed best overall.

## What I Learned

- Customers who have been around longer are less likely to leave
- People with month-to-month contracts are more likely to cancel
- Customer satisfaction scores matter a lot
- Support tickets and late payments are warning signs

## Tools I Used

- Python for everything
- Scikit-learn for the machine learning
- Pandas for handling data
- Matplotlib for charts and graphs

## How to Run This Project

1. Download or clone this project
2. Install the required packages: