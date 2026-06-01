# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
# --no-cache-dir ensures we don't store the download cache, keeping the image smaller
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and the trained model into the container
COPY main.py .
COPY ./sheng_phishing_detector_model ./sheng_phishing_detector_model

#Create an empty placeholder directory for the federated model.
#This directory will be populated by the Docker Volume when the container is run.
RUN mkdir ./federated_model_final

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Define the command to run your app using uvicorn
# We use --host 0.0.0.0 to make it accessible from outside the container
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]