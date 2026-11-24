import csv
import os
import shutil

def main():
    input_file = r"d:\Ship_Project\1555_1640.csv"
    output_file = r"d:\Ship_Project\1555_1640_shifted.csv"
    
    # 6 minutes in milliseconds
    offset_ms = 6 * 60 * 1000
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8', newline='') as outfile:
         
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        
        headers = next(reader)
        writer.writerow(headers)
        
        # Find the index of receiveTime
        try:
            time_idx = headers.index('receiveTime')
        except ValueError:
            print("错误：找不到 receiveTime 列！")
            return

        count = 0
        for row in reader:
            if len(row) > time_idx and row[time_idx].isdigit():
                # Add 6 minutes
                original_time = int(row[time_idx])
                row[time_idx] = str(original_time + offset_ms)
                count += 1
            writer.writerow(row)
            
    print(f"成功处理了 {count} 条数据，时间已整体向后平移 6 分钟。")
    
    # 覆盖原文件
    shutil.move(output_file, input_file)
    print(f"原文件 {input_file} 已被更新！")

if __name__ == "__main__":
    main()
