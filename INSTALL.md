# Installation Guide

This guide provides detailed instructions to install and run the Machine Learning Explorer application on your local machine.

## System Requirements

- Python 3.8 or higher
- 2GB+ RAM (recommended for larger datasets)
- 1GB free disk space

## Step-by-Step Installation

### 1. Install Python (if not already installed)

#### Windows
1. Download the latest Python installer from [python.org](https://www.python.org/downloads/)
2. Run the installer and check "Add Python to PATH" during installation
3. Verify the installation by opening Command Prompt and typing:
   ```
   python --version
   ```

#### macOS
1. Install Homebrew (if not already installed):
   ```
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
2. Install Python:
   ```
   brew install python
   ```
3. Verify the installation:
   ```
   python3 --version
   ```

#### Linux (Ubuntu/Debian)
1. Update package lists:
   ```
   sudo apt update
   ```
2. Install Python:
   ```
   sudo apt install python3 python3-pip
   ```
3. Verify the installation:
   ```
   python3 --version
   ```

### 2. Set Up the Project

1. Create a new directory for the project:
   ```
   mkdir ml-explorer
   cd ml-explorer
   ```

2. Download all the project files from this repository or copy them from Replit.

3. Make sure you have the following directory structure:
   ```
   ml-explorer/
   ├── app.py
   ├── pages/
   │   ├── 01_Data_Exploration.py
   │   ├── 02_Supervised_Learning.py
   │   └── 03_Unsupervised_Learning.py
   ├── utils/
   │   ├── __init__.py
   │   ├── data_utils.py
   │   ├── model_utils.py
   │   └── visualization_utils.py
   ├── .streamlit/
   │   └── config.toml
   └── local_requirements.txt
   ```

### 3. Create a Virtual Environment (Optional but Recommended)

#### Windows
```
python -m venv venv
venv\Scripts\activate
```

#### macOS/Linux
```
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

Install all required packages using the provided requirements file:

```
pip install -r local_requirements.txt
```

### 5. Create Streamlit Configuration

Create a `.streamlit` directory and `config.toml` file:

#### Windows
```
mkdir .streamlit
echo [server]>>.streamlit\config.toml
echo port = 8501>>.streamlit\config.toml
echo headless = false>>.streamlit\config.toml
```

#### macOS/Linux
```
mkdir -p .streamlit
cat > .streamlit/config.toml << EOL
[server]
port = 8501
headless = false
EOL
```

## Running the Application

1. Start the Streamlit server:

```
streamlit run app.py
```

2. Your default web browser should automatically open to `http://localhost:8501`. If not, manually open this URL in your browser.

## Troubleshooting

### Common Issues:

1. **ImportError: No module named 'streamlit'**
   - Ensure you have installed the dependencies correctly:
   ```
   pip install -r local_requirements.txt
   ```
   - Check if your virtual environment is activated (if used)

2. **Port already in use**
   - Change the port in `.streamlit/config.toml` to another number (e.g., 8502)

3. **File Upload Issues**
   - Ensure your browser has permissions to access local files
   - Limit file size to under 200MB

4. **Slow Performance with Large Datasets**
   - Consider sampling the data before upload
   - Increase system memory if possible

5. **Visualization Errors**
   - Update plotly and matplotlib to the latest versions

## Updates and Maintenance

To update the application dependencies:

```
pip install -r local_requirements.txt --upgrade
```

## Getting Sample Datasets

If you don't have your own dataset ready, you can download sample datasets from these sources:

1. Iris Dataset (Classification):
   ```
   wget https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
   ```

2. Wine Dataset (Classification/Clustering):
   ```
   wget https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data
   ```

## Security Notes

- This application runs locally on your machine and does not send data to any external servers
- Always verify the source of any datasets you download and use