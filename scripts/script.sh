echo '
run_audio2() {
  cd /Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2 || return 1
  source .venv_audio2/bin/activate
  python -m Audio2.models.main Audio2/models/config.yaml
}
' >> ~/.zshrc

source ~/.zshrc


cd /Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2
source .venv_audio2/bin/activate

python -m pip install -U certifi
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
export REQUESTS_CA_BUNDLE=$SSL_CERT_FILE

run_audio2
