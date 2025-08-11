# Machine Learning Explorer

A comprehensive machine learning application for data exploration, supervised learning (classification/regression), and unsupervised learning (clustering/association rules) with interactive visualizations.

## Features

- **Data Exploration**: Analyze your data with descriptive statistics and visualizations
- **Supervised Learning**: Train classification and regression models
- **Unsupervised Learning**: Discover patterns using clustering and association rules
- **Interactive Visualizations**: Visualize data patterns, model performance, and results

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Clone the repository or download the source code:

```bash
git clone <repository-url>
# or download and extract the ZIP file
```

2. Navigate to the project directory:

```bash
cd ml-explorer
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

1. Start the Streamlit server:

```bash
streamlit run app.py
```

2. Open your web browser and go to:

```
http://localhost:8501
```

## Usage

1. **Upload Data**: Use the sidebar to upload a CSV file
2. **Explore Data**: View statistics and visualizations of your data
3. **Select Target**: Choose a target column for supervised learning
4. **Train Models**: Select and train machine learning models
5. **Visualize Results**: Explore model performance and predictions

## Project Structure

```
ml-explorer/
├── app.py                  # Main application file
├── pages/                  # Streamlit pages
│   ├── 01_Data_Exploration.py
│   ├── 02_Supervised_Learning.py
│   └── 03_Unsupervised_Learning.py
├── utils/                  # Utility modules
│   ├── data_utils.py       # Data handling functions
│   ├── model_utils.py      # Model operations
│   └── visualization_utils.py # Visualization functions
├── .streamlit/             # Streamlit configuration
│   └── config.toml
├── requirements.txt        # Dependencies
└── README.md               # This file
```

## Sample Datasets

If you don't have a dataset ready, you can use these well-known datasets:

- [Iris Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data) - Classification
- [Boston Housing](https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv) - Regression
- [Wine Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data) - Classification/Clustering
- [Mall Customers](https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/datasets/Mall_Customers.csv) - Clustering

## Troubleshooting

- **File Upload Issues**: Make sure your CSV file is valid and not too large (< 200MB)
- **Browser Compatibility**: The application works best with Chrome, Firefox, or Edge
- **Model Training Errors**: If you encounter errors during model training, check for missing values or unsupported data types in your dataset

## License

This project is licensed under the MIT License - see the LICENSE file for details.