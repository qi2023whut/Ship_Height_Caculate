# tools/shift_ais_time.py
"""
AIS 数据时间平移工具

把 AIS CSV 里的 ``receiveTime`` 整列平移一个固定偏移量（毫秒），
用于把 AIS 接收时间对齐到相机拍摄时间。

用法（路径全部由命令行给出，不写死）::

    python tools/shift_ais_time.py 输入.csv [输出.csv] [--offset-min 6]

默认行为与历史脚本一致：平移 +6 分钟，并把结果写回原文件。
要保留原文件请显式给出输出路径。
"""
import argparse
import csv
import os
import shutil
import sys


def shift_ais_time(input_file: str, output_file: str, offset_ms: int) -> int:
    """
    把 CSV 里的 receiveTime 列整体平移

    :param input_file: 输入 CSV
    :param output_file: 输出 CSV
    :param offset_ms: 平移量（毫秒）
    :return: 实际改写的行数
    """
    with open(input_file, 'r', encoding='utf-8-sig', newline='') as infile, \
            open(output_file, 'w', encoding='utf-8', newline='') as outfile:
        reader = csv.reader(infile)
        writer = csv.writer(outfile)

        headers = next(reader, None)
        if not headers:
            raise ValueError("输入 CSV 为空")
        writer.writerow(headers)

        try:
            time_idx = headers.index('receiveTime')
        except ValueError:
            raise ValueError("找不到 receiveTime 列！")

        count = 0
        for row in reader:
            if len(row) > time_idx and row[time_idx].isdigit():
                row[time_idx] = str(int(row[time_idx]) + offset_ms)
                count += 1
            writer.writerow(row)
    return count


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='AIS 数据时间平移工具')
    parser.add_argument('input', help='输入 CSV 路径')
    parser.add_argument('output', nargs='?', default='',
                        help='输出 CSV 路径（省略则写回输入文件）')
    parser.add_argument('--offset-min', type=float, default=6.0,
                        help='平移量（分钟，默认 6）')
    args = parser.parse_args(argv)

    if not os.path.exists(args.input):
        print(f"错误：输入文件不存在: {args.input}")
        return 1

    offset_ms = int(round(args.offset_min * 60 * 1000))
    in_place = not args.output
    output = args.output or (args.input + '.shifted.tmp')

    try:
        count = shift_ais_time(args.input, output, offset_ms)
    except Exception as exc:
        print(f"处理失败: {exc}")
        return 1

    if in_place:
        shutil.move(output, args.input)
        print(f"原文件 {args.input} 已被更新！")
    else:
        print(f"已写出 {output}")
    print(f"成功处理了 {count} 条数据，时间已整体{'向后' if offset_ms >= 0 else '向前'}"
          f"平移 {abs(offset_ms) / 60000:.2f} 分钟。")
    return 0


if __name__ == '__main__':
    sys.exit(main())
