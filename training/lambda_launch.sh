#!/usr/bin/env bash
# Launch a Lambda Cloud instance through the API and wait for its IP (the counterpart of terminate.sh).
#   training/lambda_launch.sh                 # list ssh keys, filesystems and the regions with A100 capacity, launch nothing
#   training/lambda_launch.sh launch          # launch with the settings below (override with env vars), print the IP when it is up
# Key: $LAMBDA_KEY_FILE or ~/.lambda_api_key (never printed). API: https://docs.lambda.com/api/cloud (spec v1.10):
# POST /instance-operations/launch needs region_name, instance_type_name and exactly one ssh key name; file_system_names
# mounts an existing filesystem by name; the response is {"data": {"instance_ids": [...]}}; one launch per 12 s;
# no capacity = HTTP 400 "instance-operations/launch/insufficient-capacity". Status goes booting -> active.
set -euo pipefail
API=https://cloud.lambdalabs.com/api/v1
KEY=$(tr -d '[:space:]' < "${LAMBDA_KEY_FILE:-$HOME/.lambda_api_key}")
TYPE=${TYPE:-gpu_1x_a100_sxm4}; REGION=${REGION:-us-east-1}; FSNAME=${FSNAME:-franka-pour-over}
SSH_KEY=${SSH_KEY:-}                         # the Lambda name of the ssh key (see the listing); required for launch
NAME=${NAME:-franka-$(date +%m%d)}
api() { curl -s -u "$KEY:" "$API/$1" "${@:2}"; }
py() { python3 -c "import json,sys; d=json.load(sys.stdin); $1"; }
if [ "${1:-}" != "launch" ]; then
  echo "--- ssh keys";    api ssh-keys    | py 'print(*[k["name"] for k in d["data"]], sep="\n")'
  echo "--- filesystems"; api filesystems | py 'print(*[f"{f[\"name\"]}  {f[\"region\"][\"name\"]}  in_use={f.get(\"is_in_use\")}" for f in d["data"]], sep="\n")'
  echo "--- regions with $TYPE capacity now"
  api instance-types | py "t=d['data'].get('$TYPE'); print(*[r['name'] for r in (t or {}).get('regions_with_capacity_available', [])] or ['none'], sep='\n')"
  echo "--- running instances"; api instances | py 'print(*[f"{i[\"id\"]}  {i.get(\"ip\")}  {i[\"status\"]}  {i[\"instance_type\"][\"name\"]}  {i[\"region\"][\"name\"]}" for i in d["data"]] or ["none"], sep="\n")'
  echo; echo "launch with:  SSH_KEY=<name> $0 launch      (TYPE=$TYPE REGION=$REGION FSNAME=$FSNAME NAME=$NAME)"
  exit 0
fi
[ -n "$SSH_KEY" ] || { echo "set SSH_KEY=<Lambda ssh key name> (run without arguments to list them)"; exit 1; }
BODY=$(printf '{"region_name":"%s","instance_type_name":"%s","ssh_key_names":["%s"],"file_system_names":["%s"],"name":"%s"}' "$REGION" "$TYPE" "$SSH_KEY" "$FSNAME" "$NAME")
echo "launching $TYPE in $REGION with filesystem $FSNAME, key $SSH_KEY, name $NAME"
RESP=$(api instance-operations/launch -H "Content-Type: application/json" -d "$BODY")
ID=$(echo "$RESP" | py 'print(d.get("data",{}).get("instance_ids",[""])[0] if "data" in d else "")')
[ -n "$ID" ] || { echo "launch failed: $RESP"; exit 1; }
echo "instance $ID launched; waiting for it to become active"
for i in $(seq 1 60); do
  sleep 15
  read -r STATUS IP < <(api "instances/$ID" | py 'print(d["data"]["status"], d["data"].get("ip") or "-")')
  echo "  $(date +%T) $STATUS $IP"
  [ "$STATUS" = active ] && [ "$IP" != "-" ] && { echo "READY ubuntu@$IP  (id $ID)"; exit 0; }
done
echo "still not active after 15 min; check the dashboard"; exit 1
