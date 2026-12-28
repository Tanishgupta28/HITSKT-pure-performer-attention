while true; do
 echo "$(date -u +%FT%TZ) $(df -B1 /workspace|tail -1|awk '{print $4}') $(nvidia-smi|grep -m1 'MiB /'|awk '{print $7}')"
 sleep 20
done
