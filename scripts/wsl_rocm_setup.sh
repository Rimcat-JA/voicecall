#!/usr/bin/env bash
# VoiceCall: WSL2 の Ubuntu 24.04 に ROCm 7.2.1 と librocdxg (ROCDXG) を入れる。
#
# 利用者が自分で実行する (sudo のパスワードを求められる):
#   bash ~/voicecall/scripts/wsl_rocm_setup.sh
#
# 手順の出典 (2026-12-19 確認):
#   AMD ROCm on Radeon の WSL 手順 (howto_wsl): Adrenalin for WSL2 → WSL → ROCm → librocdxg
#   librocdxg の README: ROCm 7.2.x には rocdxg 1.2.x を使う。7.13 より前の ROCm では HSA_ENABLE_DXG_DETECTION=1 が必要
# Windows 側には「AMD Software: Adrenalin Edition for WSL2」(26.2.2 以降) が必要。
set -euo pipefail

ROCM_VER=7.2.1
AMDGPU_DEB=amdgpu-install_7.2.1.70201-1_all.deb
ROCDXG_VER=1.2.2

if ! grep -qi microsoft /proc/version; then
  echo "WSL2 の中で実行してください" >&2
  exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

echo "== 1/4 基本パッケージ"
sudo apt-get update
sudo apt-get install -y libatomic1 libquadmath0 python3.12-venv python3-pip wget

echo "== 2/4 ROCm ${ROCM_VER} (ユーザー空間のみ。WSL にカーネルドライバーは入れない)"
wget -q "https://repo.radeon.com/amdgpu-install/${ROCM_VER}/ubuntu/noble/${AMDGPU_DEB}"
sudo apt-get install -y "./${AMDGPU_DEB}"
sudo amdgpu-install -y --usecase=rocm --no-dkms

echo "== 3/4 librocdxg ${ROCDXG_VER} (WSL の /dev/dxg 経由で GPU を使う)"
wget -q "https://github.com/ROCm/librocdxg/releases/download/v${ROCDXG_VER}/rocdxg-roct_${ROCDXG_VER}_amd64.deb"
sudo apt-get install -y "./rocdxg-roct_${ROCDXG_VER}_amd64.deb"

echo "== 4/4 権限と環境変数"
sudo usermod -a -G render,video "$USER"
if ! grep -q HSA_ENABLE_DXG_DETECTION ~/.profile; then
  echo 'export HSA_ENABLE_DXG_DETECTION=1  # ROCm 7.2.x の WSL で必要 (voicecall)' >> ~/.profile
fi

echo
echo "完了しました。グループと環境変数を反映するため、Windows の PowerShell で次を実行してから Ubuntu を開き直してください:"
echo "  wsl --shutdown"
