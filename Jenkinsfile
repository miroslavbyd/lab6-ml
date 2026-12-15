
pipeline {
    agent {
        docker {
            image 'ium-trainer:1.0'
        }
    }

    options {
        skipDefaultCheckout(true)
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
                sh 'uv run pytest'
            }
        }
    }

    post {
        success {
            archiveArtifacts artifacts: 'models/iris_model.joblib',
                             allowEmptyArchive: false
        }
    }
}
