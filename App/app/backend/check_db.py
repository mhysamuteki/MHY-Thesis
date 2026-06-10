
from main import Base, engine


Base.metadata.drop_all(bind=engine)

Base.metadata.create_all(bind=engine)

print("数据库已重建！")