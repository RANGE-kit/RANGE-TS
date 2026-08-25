#!/bin/bash

# Usage: bash fix_restart.sh neb-r-0-r-0-1.restart

RESTART_FILE=$1

if [ -z "$RESTART_FILE" ]; then
    echo "Usage: $0 <restart_file>"
    exit 1
fi

# (1) Extract the current project name from the restart file
OLD_NAME=$(grep 'PROJECT_NAME' $RESTART_FILE | awk '{print $2}')
echo "Found project name: $OLD_NAME"

# Replace PROJECT_NAME and OUTPUT_FILE_NAME in the restart file
sed -i "s/PROJECT_NAME.*/PROJECT_NAME neb/" $RESTART_FILE
sed -i "s/OUTPUT_FILE_NAME.*/OUTPUT_FILE_NAME output-neb.out/" $RESTART_FILE
echo "Updated $RESTART_FILE"

# (2) Rename all files in current directory with the old project name prefix
#for f in ${OLD_NAME}*; do
#    if [ -f "$f" ]; then
#        NEW_NAME="neb${f#$OLD_NAME}"
#        mv "$f" "$NEW_NAME"
#        echo "Renamed: $f -> $NEW_NAME"
#    fi
#done

echo "Done."
