FROM python:3.10-slim-bookworm

# Cài wget, curl, git (không cài openjdk từ apt)
RUN apt-get update && apt-get install -y \
    wget \
    curl \
    git \
    unzip \
    procps \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Cài Temurin JDK 21 từ Adoptium
ENV JAVA_HOME=/opt/java/openjdk
RUN mkdir -p $JAVA_HOME \
    && curl -L -o /tmp/openjdk21.tar.gz \
    "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.6%2B7/OpenJDK21U-jdk_x64_linux_hotspot_21.0.6_7.tar.gz" \
    && tar -xzf /tmp/openjdk21.tar.gz -C $JAVA_HOME --strip-components=1 \
    && rm /tmp/openjdk21.tar.gz

ENV PATH=$JAVA_HOME/bin:$PATH

# Cài Spark
ENV SPARK_VERSION=3.5.0
ENV HADOOP_VERSION=3
ENV SPARK_HOME=/opt/spark

RUN wget -q --tries=5 --timeout=30 \
    https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz \
    && tar -xzf spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz -C /opt \
    && mv /opt/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION} ${SPARK_HOME} \
    && rm spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz

ENV PATH=$PATH:$SPARK_HOME/bin

# Cài Python packages
COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install --no-cache-dir --default-timeout=2000 --retries 20 \
    torch --index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir --default-timeout=2000 --retries 20 \
    -r requirements.txt

WORKDIR /workspace