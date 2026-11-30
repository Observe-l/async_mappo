import kagglehub

# Download latest version
path = kagglehub.dataset_download("tapanbatla/scania-component-x-dataset-2025")

print("Path to dataset files:", path)