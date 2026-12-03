#!/bin/bash
# BF16全年度実験: 2台並列起動
# 台1: 112-115 (v3 + raw)
# 台2: 116-119 (v3 + raw)
#
# Usage: bash launch_bf16_2instances.sh
# 事前確認: vCPU quota >= 8 (2台 x 4 vCPU)

set -euo pipefail

PROFILE="jmle"
REGION="ap-northeast-1"
INSTANCE_TYPE="g6e.xlarge"
KEY_NAME="jmle-gpu-key"
VOLUME_SIZE=100
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Security Group ID (既存)
SG_ID=$(aws ec2 describe-security-groups \
  --profile "$PROFILE" \
  --region "$REGION" \
  --filters "Name=group-name,Values=jmle-gpu-sg" \
  --query 'SecurityGroups[0].GroupId' \
  --output text)

# Deep Learning AMI (x86_64, OSS Nvidia Driver)
AMI_ID=$(aws ec2 describe-images \
  --profile "$PROFILE" \
  --region "$REGION" \
  --owners amazon \
  --filters \
    "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" \
    "Name=state,Values=available" \
    "Name=architecture,Values=x86_64" \
  --query 'Images | sort_by(@, &CreationDate) | [-1].ImageId' \
  --output text)

echo "SG: $SG_ID"
echo "AMI: $AMI_ID"
echo ""

# Launch Instance 1 (112-115)
echo "[Instance 1] Launching (112-115)..."
INSTANCE1_ID=$(aws ec2 run-instances \
  --profile "$PROFILE" \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" \
  --security-group-ids "$SG_ID" \
  --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_SIZE,\"VolumeType\":\"gp3\"}}]" \
  --user-data file://${SCRIPT_DIR}/userdata_instance1.sh \
  --instance-initiated-shutdown-behavior stop \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=jmle-bf16-112-115},{Key=Project,Value=jmle-gemma4}]" \
  --query 'Instances[0].InstanceId' \
  --output text)
echo "  ID: $INSTANCE1_ID"

# Launch Instance 2 (116-119)
echo "[Instance 2] Launching (116-119)..."
INSTANCE2_ID=$(aws ec2 run-instances \
  --profile "$PROFILE" \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" \
  --security-group-ids "$SG_ID" \
  --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_SIZE,\"VolumeType\":\"gp3\"}}]" \
  --user-data file://${SCRIPT_DIR}/userdata_instance2.sh \
  --instance-initiated-shutdown-behavior stop \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=jmle-bf16-116-119},{Key=Project,Value=jmle-gemma4}]" \
  --query 'Instances[0].InstanceId' \
  --output text)
echo "  ID: $INSTANCE2_ID"

# Wait for running
echo ""
echo "Waiting for instances..."
aws ec2 wait instance-running \
  --instance-ids "$INSTANCE1_ID" "$INSTANCE2_ID" \
  --profile "$PROFILE" \
  --region "$REGION"

# Get IPs
IP1=$(aws ec2 describe-instances --instance-ids "$INSTANCE1_ID" --profile "$PROFILE" --region "$REGION" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
IP2=$(aws ec2 describe-instances --instance-ids "$INSTANCE2_ID" --profile "$PROFILE" --region "$REGION" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

echo ""
echo "============================================"
echo "  Both instances launched!"
echo "============================================"
echo ""
echo "  Instance 1 (112-115): $INSTANCE1_ID @ $IP1"
echo "  Instance 2 (116-119): $INSTANCE2_ID @ $IP2"
echo ""
echo "  SSH:"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP1}"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP2}"
echo ""
echo "  Clone確認 (user-data実行中):"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP1} 'ls /home/ubuntu/jmle-gemma4-runpod/'"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP2} 'ls /home/ubuntu/jmle-gemma4-runpod/'"
echo ""
echo "  進捗確認:"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP1} 'tail -20 /var/log/user-data.log'"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP2} 'tail -20 /var/log/user-data.log'"
echo ""
echo "  完了確認:"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP1} 'ls /tmp/complete.marker'"
echo "    ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${IP2} 'ls /tmp/complete.marker'"
echo ""
echo "  結果回収:"
echo "    scp -i ~/.ssh/${KEY_NAME}.pem -r ubuntu@${IP1}:/home/ubuntu/jmle-gemma4-runpod/answers/ /tmp/answers_112-115/"
echo "    scp -i ~/.ssh/${KEY_NAME}.pem -r ubuntu@${IP2}:/home/ubuntu/jmle-gemma4-runpod/answers/ /tmp/answers_116-119/"
echo ""
echo "  Terminate:"
echo "    aws ec2 terminate-instances --instance-ids $INSTANCE1_ID $INSTANCE2_ID --profile $PROFILE --region $REGION"
echo ""
echo "  Private化 (clone確認後):"
echo "    gh repo edit rehabilitation-collaboration/jmle-gemma4-runpod --visibility private"
