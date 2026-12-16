#!/bin/sh
# ETDI-1.0.3241 (AC-ETDI-1.0.764 rollout step 1, f-5 v1.059): run USS-RS with its Neo4j credential from a gitignored
# env file. Usage: sh uss_neo4j_env.sh <envfile> -- <command…>
#
# The file is parsed, never sourced: only lines NEO4J_URI=…, NEO4J_USER=… and NEO4J_PASSWORD=… are read (surrounding
# single or double quotes stripped), and only those three names reach the command; every inherited NEO4J_* is dropped.
# A missing file, or a blank or absent NEO4J_PASSWORD, exits 78 (EX_CONFIG) naming the file and the setting; the
# command never runs. Nothing here prints a value. Run by the launchd job com.kevintoles.unified-search-rs and by the
# services.toml semantic-search spawn. Template: config/uss-neo4j.env.example.
file=${1:-}
[ $# -ge 2 ] && [ "$2" = "--" ] || { echo "usage: uss_neo4j_env.sh <envfile> -- <command...>" >&2; exit 64; }
shift 2
[ $# -ge 1 ] || { echo "usage: uss_neo4j_env.sh <envfile> -- <command...>" >&2; exit 64; }

if [ ! -f "$file" ] || [ ! -r "$file" ]; then
  echo "USS Neo4j env: $file is missing or unreadable; NEO4J_PASSWORD is required (copy config/uss-neo4j.env.example and fill it in)" >&2
  exit 78
fi

for v in $(env | sed -n 's/^\(NEO4J_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done

uri=; user=; pass=
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    NEO4J_URI=*|NEO4J_USER=*|NEO4J_PASSWORD=*) ;;
    *) continue ;;
  esac
  key=${line%%=*}
  val=${line#*=}
  case "$val" in
    \"*\") val=${val#\"}; val=${val%\"} ;;
    \'*\') val=${val#\'}; val=${val%\'} ;;
  esac
  case "$key" in
    NEO4J_URI) uri=$val ;;
    NEO4J_USER) user=$val ;;
    NEO4J_PASSWORD) pass=$val ;;
  esac
done < "$file"

case "$pass" in
  *[![:space:]]*) ;;
  *) echo "USS Neo4j env: NEO4J_PASSWORD is blank or absent in $file; refusing to start USS" >&2; exit 78 ;;
esac

[ -n "$uri" ] && export NEO4J_URI="$uri"
[ -n "$user" ] && export NEO4J_USER="$user"
export NEO4J_PASSWORD="$pass"
exec "$@"
