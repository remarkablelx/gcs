"""保留调试机的独立传送带标定，通信协议与正式上位机共用。"""
if __package__:
    from . import trans
else:
    import trans


class TransBelt(trans.TransBelt):
    top_points = [(149, 73), (197, 73), (244, 73), (294, 73), (343, 73), (390, 73), (440, 73), (482, 73)]
    bottom_points = [(76, 419), (156, 422), (226, 423), (293, 425), (359, 425), (429, 423), (502, 423), (567, 423)]


print_help_menu = trans.print_help_menu


def manual_control_main():
    trans.manual_control_main(TransBelt)


if __name__ == "__main__":
    manual_control_main()
