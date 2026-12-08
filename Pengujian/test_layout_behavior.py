from layout_behavior import should_use_split_view


def test_base_station_split_threshold():
    assert should_use_split_view(900, 600) is False
    assert should_use_split_view(500, 600) is True


def test_robot_split_threshold():
    assert should_use_split_view(900, 600) is False
    assert should_use_split_view(500, 600) is True
