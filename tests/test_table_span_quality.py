"""合并标签偏离所声明行组时只标不确定，不推导或改写分组。"""

from knowledge.ingestion.document_processing import (
    BlockInfo,
    SourceRegion,
    TableBlock,
    TableCell,
)
from knowledge.ingestion.quality import QualityReport, table_structure_findings


def fixture(offset):
    cells = [
        TableCell(0, 1, c, c + 1, f"header{c}", column_header=True) for c in range(3)
    ]
    for row in range(1, 10):
        for col in (1, 2):
            y = row * 0.05
            cells.append(
                TableCell(
                    row,
                    row + 1,
                    col,
                    col + 1,
                    str(row * col),
                    regions=(
                        SourceRegion(
                            1, (0.3 * col, y - 0.005, 0.3 * col + 0.05, y + 0.005)
                        ),
                    ),
                )
            )
    for text, start, end in (("groupA", 1, 5), ("groupB", 5, 10)):
        center = ((start + end - 1) / 2 + offset) * 0.05
        cells.append(
            TableCell(
                start,
                end,
                0,
                1,
                text,
                regions=(SourceRegion(1, (0.05, center - 0.005, 0.2, center + 0.005)),),
            )
        )
    return TableBlock(
        BlockInfo("table", "report", (SourceRegion(1, (0.01, 0.01, 0.95, 0.80)),)),
        10,
        3,
        tuple(cells),
    )


def test_repeated_half_row_offset_is_uncertain_without_changing_any_cell():
    table = fixture(0.5)
    original = table.cells
    findings = table_structure_findings(table)
    assert [f.code for f in findings] == ["table_spans_geometry_unverified"]
    assert QualityReport("report", "docling", findings).uncertain_block_ids == (
        "table",
    )
    assert table.cells == original


def test_centered_groups_with_consistent_rows_remain_usable():
    assert table_structure_findings(fixture(0)) == ()
