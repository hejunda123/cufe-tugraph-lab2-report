#!/bin/bash
set -e
CFG=/usr/local/etc/lgraph.json
DATA=/var/lib/lgraph/data
lgraph_server -c $CFG -d stop || true
sleep 3
pkill -f lgraph_server || true
sleep 2
rm -rf /var/lib/lgraph/data
mkdir -p /var/lib/lgraph/data
lgraph_import -c /mnt/d/wsl-tugraph/lab2b/import.json -d $DATA -g default 2>&1 | tail -8
echo IMPORT_DONE
lgraph_server -c $CFG -d start --enable_plugin true
sleep 8
echo 'MATCH (n:person) RETURN count(n) AS persons;' | lgraph_cli
echo 'MATCH ()-[r:trust]->() RETURN count(r) AS trust_edges;' | lgraph_cli
echo 'MATCH ()-[r:trust]->() WHERE r.rating > 0 RETURN count(r) AS positive;' | lgraph_cli
