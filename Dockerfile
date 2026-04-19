# Use an official Python runtime as a parent image
FROM python:3.13-slim

# Set environment variables to prevent Python from writing .pyc files
# and to ensure stdout is logged properly
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory in the container
WORKDIR /app

# Copy the API requirements file
COPY api/requirements.txt /app/api/requirements.txt

# Install API dependencies
RUN pip install --no-cache-dir -r api/requirements.txt

# Copy the core fedphysics package and API code
COPY fedphysics/ /app/fedphysics/
COPY api/ /app/api/
COPY configs/ /app/configs/

# If the model exists at build time, pull it in. 
# In production, this might be mounted via a volume instead.
COPY results/global_model.pt /app/results/global_model.pt

# Expose the API port
EXPOSE 8000

# Run the FastAPI server using Uvicorn
CMD ["uvicorn", "main:app", "--app-dir", "api", "--host", "0.0.0.0", "--port", "8000"]
