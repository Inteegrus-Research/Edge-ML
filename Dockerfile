# Dockerfile for Edge Gateway
# Base Image: Lightweight Python for IoT Devices (Raspberry Pi/Jetson)
FROM python:3.9-slim-buster

# 1. Set working directory in the container
WORKDIR /app

# 2. Copy dependency file
COPY requirements.txt .

# 3. Install dependencies (Optimized for Edge)
# --no-cache-dir reduces the image size significantly
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the entire application code
COPY . .

# 5. Expose the port (if creating an API) or just run the loop
# We expose 8080 for potential REST API integration
EXPOSE 8080

# 6. Command to start the Edge Control Loop
CMD ["python", "03_edge_simulation.py"]
