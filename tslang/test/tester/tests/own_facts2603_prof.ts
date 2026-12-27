export class Dev { constructor(public handle: int) {} }
@final
export class Prof {
    private own: Dev | null = null;
    init(device: Dev) { this.own = new Dev(device.handle + 1); }
}
@final
export class Holder {
    slot: Dev | null = new Dev(1);
    refill(device: Dev) { this.slot = new Dev(device.handle + 1); }
}
