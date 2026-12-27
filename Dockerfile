# Use a python env
FROM python:3.13

# set the working directory inside the container
WORKDIR /app

# prevent from creating unnecessary cache files
ENV PYTHONUNBUFFERED=1

# copy dependency list first
COPY requirements-api.txt .

# install project dependencies
RUN pip install --no-cache-dir -r requirements-api.txt

# copy API code
COPY api.py .
# copy source modules
COPY src/ ./src/
COPY models/ ./models/

# port used by fastapi
EXPOSE 8000

# Start the FastAPI application
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]


# basic flow:
#     base image
#     workdir
#     copy
#     run
#     port
#     command to execute
