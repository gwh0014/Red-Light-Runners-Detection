import kagglehub

# Download latest version
path = kagglehub.dataset_download("mbornoe/lisa-traffic-light-dataset")

print("Path to dataset files:", path)