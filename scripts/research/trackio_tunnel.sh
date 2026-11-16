#!/usr/bin/env bash
# Туннель к общему дашборду trackio на VPS (72.56.122.30, сервер слушает только
# 127.0.0.1:7860). После запуска дашборд — http://localhost:7860, и туда же
# пишет обучение при TRACKIO_SERVER_URL=http://127.0.0.1:7860.
#
# Переподключается сам: обрыв связи за ночь обучения не должен оставить
# прогон без трекера. Запускать в отдельном окне tmux.
#
#   ноутбук:  bash stable-worldmodel/scripts/research/trackio_tunnel.sh   # ключ ~/.ssh/id_ed25519
#   сервер:   bash stable-worldmodel/scripts/research/trackio_tunnel.sh ~/.ssh/trackio_tunnel
#
# На сервер обучения кладётся свой ключ для туннеля (не основной ключ
# ноутбука) и файл trackio.env с токеном записи, оба с chmod 600:
#   scp -P ПОРТ ~/.ssh/trackio_tunnel trackio.env root@ХОСТ:/root/.ssh/
# Обучение пишет на сервер после  set -a; . ~/.ssh/trackio.env; set +a
# Открытые ключи добавляет на VPS Михаил; им разрешён только этот туннель.

KEY="${1:-$HOME/.ssh/id_ed25519}"
HOST="trackio@72.56.122.30"

while true; do
    ssh -i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o StrictHostKeyChecking=accept-new \
        -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -N -L 7860:127.0.0.1:7860 "$HOST"
    echo "$(date '+%F %T') туннель упал (код $?), переподключаюсь через 10 с" >&2
    sleep 10
done
