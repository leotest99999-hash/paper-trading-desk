#!/bin/bash
set -e

echo "== Installing system packages =="
sudo apt-get update -qq || true
sudo apt-get install -y -qq python3-venv python3-pip || true

echo "== Setting up /opt/cryptobot =="
sudo mkdir -p /opt/cryptobot/static /opt/cryptobot/data
sudo cp -r /home/leomu/cryptobot_upload/* /opt/cryptobot/
if [ -f /home/leomu/cryptobot_upload/.env ]; then
    sudo cp /home/leomu/cryptobot_upload/.env /opt/cryptobot/.env
    sudo chmod 600 /opt/cryptobot/.env
fi

cd /opt/cryptobot
if [ ! -d venv ]; then
    sudo python3 -m venv venv
fi
sudo ./venv/bin/pip install -q --upgrade pip
sudo ./venv/bin/pip install -q -r requirements.txt

echo "== Configuring systemd service (cryptobot.service) =="
sudo tee /etc/systemd/system/cryptobot.service >/dev/null <<'UNIT'
[Unit]
Description=Paper Trading Desk (24/7 Quant Incubation)
After=network-online.target
Wants=network-online.target

[Service]
WorkingDirectory=/opt/cryptobot
ExecStart=/opt/cryptobot/venv/bin/python /opt/cryptobot/bot.py
Restart=always
RestartSec=8
Environment=PYTHONUNBUFFERED=1
Environment=HOST=127.0.0.1
Environment=PORT=8090
User=root

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable cryptobot >/dev/null
sudo systemctl restart cryptobot
sleep 5
sudo systemctl is-active cryptobot
sudo journalctl -u cryptobot -n 20 --no-pager
