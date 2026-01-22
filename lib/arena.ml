(** A tiny bump-style arena allocator for compiler runtime values. *)

module Handle = struct
  type 'a t = int
end

module Slot = struct
  type t = {
    mutable used : bool;
    mutable payload : Obj.t;
  }
end

module Pool = struct
  type t = {
    mutable next_id : int;
    mutable freelist : int list;
    storage : (int, Slot.t) Hashtbl.t;
  }

  let create () =
    { next_id = 0; freelist = []; storage = Hashtbl.create 256 }

  let stats pool =
    let capacity = pool.next_id in
    let in_use = capacity - List.length pool.freelist in
    (capacity, in_use)

  let alloc pool (value : 'a) : 'a Handle.t =
    let id, freelist =
      match pool.freelist with
      | hd :: tl -> (hd, tl)
      | [] ->
          let fresh = pool.next_id in
          pool.next_id <- pool.next_id + 1;
          (fresh, [])
    in
    pool.freelist <- freelist;
    let slot = { Slot.used = true; payload = Obj.repr value } in
    Hashtbl.replace pool.storage id slot;
    id

  let get pool (handle : 'a Handle.t) : 'a option =
    match Hashtbl.find_opt pool.storage handle with
    | None -> None
    | Some slot when slot.Slot.used -> Some (Obj.obj slot.payload)
    | Some _ -> None

  let recycle pool (handle : _ Handle.t) : unit =
    match Hashtbl.find_opt pool.storage handle with
    | None -> ()
    | Some slot when slot.Slot.used ->
        slot.Slot.used <- false;
        slot.payload <- Obj.repr ();
        pool.freelist <- handle :: pool.freelist
    | Some _ -> ()
end

let configure_gc ~minor_heap_size ~space_overhead =
  let control = Gc.get () in
  Gc.set
    {
      control with
      minor_heap_size;
      space_overhead;
      verbose = 0;
    }
