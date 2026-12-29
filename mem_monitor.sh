# 保存为 mem_monitor.sh，训练时后台运行: bash mem_monitor.sh &
# 进程行格式: 总RSS  x进程数  进程名  用户:RSS(x进程数) ...（每个进程名下最多列 3 个用户）
# 注意: RSS 会把共享内存(/dev/shm、Ray object store、共享库)在每个映射它的进程里各算一次，
#       所以各行相加会大于 free 的 used，只适合看相对大小。
while true; do
    ts=$(date '+%F %T')
    LC_ALL=C free -b | awk -v ts="$ts" '
        function g(x) { return x / 1073741824 }
        /^Mem:/  { printf "[%s] MEM used %.1fG / %.1fG (%.1f%%) | free %.1fG | shared %.1fG | buff/cache %.1fG | avail %.1fG\n",
                   ts, g($3), g($2), $3/$2*100, g($4), g($5), g($6), g($7) }
        /^Swap:/ { printf "      SWAP used %.1fG / %.1fG\n", g($3), g($2) }'
    df -B1 /dev/shm | awk 'NR==2 { printf "      /dev/shm used %.1fG / %.1fG\n", $3/1073741824, $2/1073741824 }'
    ps -eo rss=,user:32=,comm= \
      | awk '{ rss = $1; u = $2; sub(/^ *[0-9]+ +[^ ]+ +/, "")
               key = $0 "\t" u; s[key] += rss; n[key]++ }
             END { for (k in s) printf "%d\t%d\t%s\n", s[k], n[k], k }' \
      | sort -t$'\t' -k1,1nr \
      | awk -F'\t' '{ c = $3; sum[c] += $1; cnt[c] += $2; nu[c]++
                      if (nu[c] <= 3) users[c] = users[c] sprintf("  %s:%.1fG(x%d)", $4, $1/1048576, $2)
                      else if (nu[c] == 4) users[c] = users[c] "  ..." }
                    END { for (c in sum) printf "%10.2f GB  x%-4d %-16s%s\n", sum[c]/1048576, cnt[c], c, users[c] }' \
      | sort -rn | head -10
    echo "---"
    sleep 10
done
