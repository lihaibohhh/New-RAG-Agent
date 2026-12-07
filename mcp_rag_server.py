"""金融研报 MCP stdio 服务的兼容启动入口。"""

# from mcp_service.main import main
#
#
# if __name__ == "__main__":
#     main()



from getpass import getpass

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


def register_upload(
    db_config: dict,
    username: str,
    file_key: str,
    file_name: str,
    size_kb: int,
    simulate_error: bool = False,
) -> int:
    """登记文件和上传关系；成功一起提交，失败一起回滚。"""

    with psycopg.connect(
        **db_config,
        row_factory=dict_row,
    ) as conn:

        # 第一步：登记文件。
        # 同一个 file_key 已存在时，复用原文件，不更新其属性。
        conn.execute(
            """
            INSERT INTO demo_files (
                file_key,
                file_name,
                size_kb,
                tags,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (file_key) DO NOTHING
            """,
            (
                file_key,
                file_name,
                size_kb,
                ["文档"],
                Jsonb({"author": username}),
            ),
        )

        # 人为制造一个故障，观察刚插入的文件是否会回滚。
        if simulate_error:
            raise RuntimeError("模拟故障：文件已登记，但上传记录尚未写入")

        # 第二步：登记用户与文件的关联。
        row = conn.execute(
            """
            INSERT INTO demo_uploads (username, file_key)
            VALUES (%s, %s)
            ON CONFLICT (username, file_key) DO NOTHING
            RETURNING id
            """,
            (username, file_key),
        ).fetchone()

        # 如果没有新插入，说明已经登记过，读取原来的编号。
        if row is None:
            row = conn.execute(
                """
                SELECT id
                FROM demo_uploads
                WHERE username = %s AND file_key = %s
                """,
                (username, file_key),
            ).fetchone()

        upload_id = row["id"]

    # 正常离开上面的 with 后，事务已经提交，连接已经关闭。
    return upload_id


if __name__ == "__main__":
    db_config = {
        "host": "127.0.0.1",
        "port": 5432,
        "dbname": "pgsql_learning",
        "user": "postgres",
        "password": getpass("请输入 PostgreSQL 密码："),
    }

    # 实验一：正常登记。
    first_id = register_upload(
        db_config,
        username="小明",
        file_key="file_004",
        file_name="Python学习笔记.pdf",
        size_kb=260,
    )
    print("登记成功，记录编号：", first_id)

    # 实验二：重复登记，应该返回同一个编号。
    second_id = register_upload(
        db_config,
        username="小明",
        file_key="file_004",
        file_name="Python学习笔记.pdf",
        size_kb=260,
    )
    print("重复登记，编号相同：", first_id == second_id)

    # 实验三：中途失败，整个事务回滚。
    try:
        register_upload(
            db_config,
            username="小红",
            file_key="file_005",
            file_name="应当回滚的文件.pdf",
            size_kb=100,
            simulate_error=True,
        )
    except RuntimeError as exc:
        print("本次登记失败：", exc)
        print("该次事务已经回滚。")
