from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Todo API")

todos: dict[int, dict] = {}
counter = 1


class TodoCreate(BaseModel):
    title: str
    description: Optional[str] = ""
    done: bool = False


class TodoUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    done: Optional[bool] = None


@app.get("/")
def root():
    return {"message": "Todo API is running. Visit /docs for the interactive API."}


@app.get("/items")
def list_items(done: Optional[bool] = None):
    items = list(todos.values())
    if done is not None:
        items = [i for i in items if i["done"] == done]
    return items


@app.post("/items", status_code=201)
def create_item(todo: TodoCreate):
    global counter
    item = {"id": counter, **todo.model_dump()}
    todos[counter] = item
    counter += 1
    return item


@app.get("/items/{item_id}")
def get_item(item_id: int):
    if item_id not in todos:
        raise HTTPException(status_code=404, detail="Item not found")
    return todos[item_id]


@app.put("/items/{item_id}")
def update_item(item_id: int, todo: TodoUpdate):
    if item_id not in todos:
        raise HTTPException(status_code=404, detail="Item not found")
    item = todos[item_id]
    updates = todo.model_dump(exclude_unset=True)
    item.update(updates)
    return item


@app.delete("/items/{item_id}")
def delete_item(item_id: int):
    if item_id not in todos:
        raise HTTPException(status_code=404, detail="Item not found")
    deleted = todos.pop(item_id)
    return {"message": "Deleted", "item": deleted}


@app.get("/stats")
def get_stats():
    all_items = list(todos.values())
    done = sum(1 for i in all_items if i["done"])
    return {
        "total": len(all_items),
        "done": done,
        "pending": len(all_items) - done,
    }
