
pipeline {
    agent {
        docker {
            image 'ium-trainer:1.0'
        }
    }

    options {
        skipDefaultCheckout(true)
    }

    parameters {
        string(
            name: 'MAX_ITER',
            defaultValue: '1000',
            description: 'Maksymalna liczba iteracji modelu'
        )
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Build') {
            steps {
                sh 'uv pip install --system -r requirements.txt'
            }
        }

        stage('Lint') {
            steps {
                sh 'uv run ruff format --check .'
                sh 'uv run ruff check .'
            }
        }

        stage('Test') {
            steps {
                sh 'PYTHONPATH=. uv run pytest'
            }
        }

        stage('Data prep') {
            steps {
                sh 'uv run python prepare_data.py'
            }
        }

        stage('Train') {
            steps {
                sh "uv run python train.py --max-iter ${params.MAX_ITER}"
            }
        }

        stage('Evaluate') {
            steps {
                sh 'uv run python evaluate.py --min-accuracy 1.1'
            }
        }
    }

    post {
        success {
            archiveArtifacts artifacts: 'models/iris_model.joblib, metrics.json'
        }
    }
}
